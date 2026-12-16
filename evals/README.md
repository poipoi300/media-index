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

## GPU environment (RTX 5090, SM 12.0)

Verified on driver 620.73.04 with these versions:

- **Embedding/eval venv:** torch `2.10.0+cu130`, transformers `5.17.0`,
  sentence-transformers `6.3.0`, flash-attn `2.8.3`
  (`flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312` release wheel), omnievie `1.0.0`
  (`Tencent/OmniEVIE@af99816`), faster-whisper `1.2.1` (ctranslate2 `4.9.2`). It is a
  separate venv, not the project lock: `omnievie` depends on flash-attn, which must be the
  wheel matching torch and CUDA, and torch comes from the cu130 index. It was built with:

  ```sh
  V=~/.cache/media-index/venvs/gpu-eval
  uv venv --python 3.12 $V && export VIRTUAL_ENV=$V
  uv pip install --index-url https://download.pytorch.org/whl/cu130 \
    "torch==2.10.*" "torchvision==0.25.*" "torchaudio==2.10.*"
  uv pip install --torch-backend cu130 \
    https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl \
    "transformers>=5.13.1,<5.18" "sentence-transformers[image,video]==6.3.0" "accelerate>=1.1" \
    "omnievie @ git+https://github.com/Tencent/OmniEVIE@af998169e5c5edd50ab1f2b6aa21d2c47e21654a" \
    scipy scikit-learn pypdfium2 faster-whisper soundfile librosa polars pyarrow av \
    pytest pytest-asyncio -e .
  ```
- **Gated DeltaNet kernels:** flash-linear-attention `0.6.1` needs Triton >= 3.7.1 on
  Blackwell, and torch 2.10 ships Triton 3.6. With it, batched outputs drift (cosine 0.992
  vs 0.9996 for the torch path), so the evals block it (`--gdn-kernel torch`) and use
  transformers' reference implementation. `causal_conv1d` is not installed (torch fallback).
- **Audio captioner venv:** vLLM `0.34.0` (torch `2.14.0+cu130`, transformers `5.22.2`) in
  its own environment for Qwen3-Omni-30B-A3B-Captioner AWQ.

## `media-index#2` Live GPU Bakeoff (pre-registered 2026-12-04)

No personal labelled query set exists yet, so selection runs on a reproducible public
stand-in built by [`public_bakeoff.py`](public_bakeoff.py) (seed `20261204`): one mixed
corpus of 1000 Flickr30k photos, 2470 ViDoRe V3 computer-science + HR page images, 300
MSR-VTT clips and 1000 SciFact abstracts, with 100 text queries per kind. Each query is
ranked against every item of every kind, so cross-modal confusions count.

```sh
# GPU eval venv: torch cu130, transformers 5.17, sentence-transformers 6.3, flash-attn, omnievie
python evals/public_bakeoff.py --out ~/.cache/media-index/evals/public-bakeoff-v1
HF_HUB_OFFLINE=1 python evals/run_bakeoff.py \
  --dataset ~/.cache/media-index/evals/public-bakeoff-v1/dataset.json \
  --run-dir ~/.cache/media-index/evals/runs/public-bakeoff-v1
python evals/run_bakeoff.py --dataset ... --run-dir ... --report evals/results/bakeoff_public_v1
```

Models run one at a time on the otherwise idle RTX 5090. Representations are checkpointed
per kind every 120 s, and a rerun resumes from them. Every model gets the same decoded
inputs: video uses OmniEVIE's keyframe sampler (16 frames per 60 s segment) as a frame list,
and each model keeps its shipped pixel budget. The Qwen3.5 models (OmniEVIE, WeMM) use
transformers' torch Gated DeltaNet path (`--gdn-kernel torch`), because
flash-linear-attention on Triton 3.6 is unsupported on SM 12.0.

**Decision rules, fixed before the full run:**

1. **Retrieval.** The primary metric is macro MRR over the four kinds. Secondary metrics are
   macro Recall@10 and R@1. The winner is the model with the highest macro MRR whose paired
   bootstrap 95% CI against OmniEVIE-4B excludes 0 (10,000 resamples of queries, stratified
   by kind). If no challenger clears that bar, OmniEVIE-4B stays, per the prior decision in
   `#2`, because it also brings localization and a 64-byte-per-centroid index. A challenger
   whose CI excludes 0 wins only if its peak indexing VRAM fits the 16 GiB coexistence
   budget. A per-kind loss larger than 0.05 MRR is reported as a known gap, not used as a veto.
2. **PCA layout gate (4-way, `evaluate_pca_layout_gate`).** Leave-one-out 5-NN label purity
   in deterministic 3D PCA, fitted on the whole catalog the way the Spatial Renderer fits it.
   The variants are OmniEVIE 64D `mu_avg`, OmniEVIE mean-pooled 2048D tokens, MUVERA FDE of
   OmniEVIE centroids, and WeMM-Embedding-4B. Qwen3-VL-Embedding-2B and Ovis are reported for
   information only. OmniEVIE alone is used if its best variant is within 0.02 of WeMM
   (the existing rule). Otherwise the index is hybrid: OmniEVIE for search plus a
   single-vector layout pass. Paired bootstrap CIs over items are reported next to the point
   estimate. The gate runs on four label sets with [`pca_gate.py`](pca_gate.py):
   imagenette2-320 photo classes (the 500 `#6` validation photos and the 500 held-out test
   photos), the 300 MSR-VTT clips by category, and a 700-item mixed set (100 photos, 100 CS
   pages, 100 HR pages, 100 abstracts, 300 clips) labelled by source. OmniEVIE alone must pass
   every set; one failure means a hybrid index.
3. **Throughput claims.** Use ABBA ordering with at least 5 timed runs per side after
   warm-up, two-sided Mann-Whitney permutation p-values, and a named limiter. The
   single-pass files/s in the bakeoff table are descriptive only.

Known limitations: public data stands in for the personal catalog. Ovis-Omni-Embedding-3B
ships no reference encoder, so its prompt is reconstructed from ms-swift's `*_emb` templates
(`"Represent the user's input."` system prompt, empty assistant turn, `<|endoftext|>` pooled).
Video-span localization is not scored, because QVHighlights is gated.

### Result (2026-12-05)

Reports: [`results/bakeoff_public_v1.md`](results/bakeoff_public_v1.md),
[`results/pca_gate_v1.md`](results/pca_gate_v1.md),
[`results/omnievie_throughput_v1.json`](results/omnievie_throughput_v1.json).

| Model | Macro MRR | Δ vs OmniEVIE [95% CI] | Peak indexing VRAM |
|---|---:|---:|---:|
| Qwen3-VL-Embedding-2B | **0.781** | +0.040 [+0.006, +0.072] | 6.2 GiB |
| WeMM-Embedding-4B | 0.766 | +0.024 [−0.009, +0.057] | 18.7 GiB |
| OmniEVIE-4B | 0.742 | — | 17.5 GiB |
| Ovis-Omni-Embedding-3B | 0.165 | −0.577 [−0.615, −0.538] | 13.8 GiB |

- **Retrieval (rule 1): Qwen3-VL-Embedding-2B wins.** It has the highest macro MRR, its CI
  against OmniEVIE excludes 0, and it fits the 16 GiB budget. WeMM's CI includes 0, and it
  would also be over budget. Known gaps over 0.05 MRR against OmniEVIE: photos (0.821 vs
  0.962) and pages (0.700 vs 0.879). Qwen3-VL is far ahead on video (0.773 vs 0.251).
  The margin is thin: one-sided p ≈ 0.01 for the CI, which would not survive a correction
  for three challengers, and it depends on the corpus mix (1000 photos to 300 clips).
- **Why OmniEVIE lost.** In one mixed corpus its video-target scores sit below its photo
  scores, so photos fill 695 of the 1000 top-10 slots for video queries. Ranked within each
  kind (post hoc, not part of the rule) it scores 0.890 macro MRR against Qwen3-VL's 0.828,
  so per-modality score calibration could change the result (`#10`). Qwen3-VL has the same
  bias the other way: videos fill 639 of the 1000 top-10 slots for photo queries, and its
  photo and page MRR rise to 0.925 and 0.784 within kind.
- **Localization.** OmniEVIE's page boxes did not work on ViDoRe V3: 81% of queries get no
  box at the official 5% area cap, mean IoU 0.019. That advantage from `#2`'s prior decision
  does not hold here.
- **PCA gate (rule 2).** OmniEVIE alone would fail imagenette-test (best variant −0.076
  against WeMM) and need a hybrid index. Rule 2 was written for OmniEVIE keeping search;
  with Qwen3-VL selected, its own vectors are within 0.02 of WeMM, or above it, on all four
  sets (+0.046, −0.002, +0.047, −0.003), so one single-vector model serves both search and
  layout. Applying the gate's bar to the winner is an adaptation, recorded as such.
- **OmniEVIE batching (rule 3).** Production `OmniEVIE4BBackend`, `max_batch_size` 1 vs 8,
  7 ABBA runs per side after 2 warm-ups (host load average 11–17 from other work):
  photos 28.8 → 39.6 items/s (1.38×, p = 0.0006), texts 22.3 → 25.6 (1.15×, p = 0.011),
  1700×2200 pages 1.44 → 1.48 (no measurable difference, p = 0.54). Those pages are about
  3.7k tokens each, so the 16k-token cap batches them 4 at a time with no gain. GPU
  utilization was 70–88% with 1.8–4 CPU cores busy, so CPU-side ST-HAC pooling and packing
  is a likely co-limiter (not profiled). Peak VRAM was 12.9 GiB here, but the bakeoff
  peaked at 17.5 GiB on mixed page sizes through the same backend, which is over the
  16 GiB budget. bf16 batched vectors differ from batch 1 by at most 0.03 per component;
  in fp32 the GPU tests show right-padded text batches match batch 1 within 1e-4 (and
  that the check fails when pads leak), and same-geometry image buckets match within 5e-3
  max abs (cosine > 0.9999, GEMM-shape rounding rather than padding).
- **Ovis** scores near chance on every kind. Its prompt is reconstructed (no reference
  encoder ships), so this most likely measures the reconstruction, not the model.

Production serves the winner through `TransformersLayoutBackend`:
`media-index --backend transformers --model Qwen/Qwen3-VL-Embedding-2B` (or
`MEDIA_INDEX_MODEL`). It uses the shipped 1.31 MP image budget and embeds each 60 s video
segment as one native video input. `tests/test_qwen3_vl_gpu.py` checks the encoder against
the bakeoff's sentence-transformers encoder on the same inputs (cosine ≥ 0.99 on photos,
pages, texts, queries and video). Frame sampling differs: production takes 4 evenly spaced
frames per 60 s segment, the bakeoff took OmniEVIE's 16-per-minute keyframes, so production
video retrieval is not measured here. It is the default `--model` since this result. OmniEVIE stays a
library backend (not a CLI option) until it handles GPU yield leases and its storage key
covers hybrid configurations.

## `media-index#10` Calibrated Mixed-Corpus Rerun (pre-registered 2026-12-16)

`#2` ranked every query against one mixed corpus, and OmniEVIE-4B lost mainly because its
video-target scores sit below its general-query scores on other kinds. This rerun calibrates
scores per item kind, fits the calibration without the evaluated queries, and repeats the
OmniEVIE-4B vs Qwen3-VL-Embedding-2B comparison on fresh queries.
[`calibrated_bakeoff.py`](calibrated_bakeoff.py) runs it and
[`score_calibration.py`](score_calibration.py) holds the calibrators.

```sh
P=~/.cache/media-index/venvs/gpu-eval/bin/python
$P -I evals/calibrated_bakeoff.py build      # CPU, fresh evaluation split
HF_HUB_OFFLINE=1 $P -I evals/calibrated_bakeoff.py encode   # GPU, a few minutes
$P -I evals/calibrated_bakeoff.py select     # CPU, fit split only; committed before evaluate
$P -I evals/calibrated_bakeoff.py evaluate   # CPU, writes results/bakeoff_calibrated_v1.*
```

**Data.**

- **Corpus:** the v1 corpus, unchanged. The split file references `public-bakeoff-v1/dataset.json`
  by SHA-256 and never copies or resamples it, and `encode` reuses v1's frozen corpus vectors.
- **Fit split:** the 400 v1 queries. They were evaluated in `#2` and drove this diagnosis, so
  they are only used to fit and select the calibration.
- **Evaluation split:** fresh queries (seed `20261216`, one generator per source stratum). A
  candidate is dropped if any relevant item is missing from the corpus, if its normalized text
  is shared with another candidate of its kind (two MSR-VTT clips share each of two captions)
  or with a v1 query, or if it shares any relevant item with a v1 query. That leaves 200
  Flickr30k captions, 128 ViDoRe V3 queries (64 per domain; computer science has only 64
  page-disjoint English queries), 196 MSR-VTT clips (every eligible one) and 28 SciFact test
  claims. The 28 are every fresh test claim whose abstracts are all in the 1000-abstract
  corpus and not v1 targets; they cover 23 distinct abstracts. More claims would mean
  re-encoding a larger text corpus. Train claims are not used, since they may be in the
  models' training data. The built split's SHA-256 is `7997f29f…f81b45`.

**Scores.** Each model is calibrated on the score production merges: OmniEVIE-4B's gated
noise-floor MaxSim divided by `sum(w) * (1 + beta * (1 - theta))`, as in
`gated_noise_floor_maxsim`, and Qwen3-VL's cosine. The gate weights sum to the query's token
count, and the video-target query adds an instruction prefix, so v1's unnormalized sums do
not order kinds the way production does. Those sums are kept only for the reproduction gate
and one replication row.

**Reproduction gate.** `encode` re-encodes the v1 queries with v1's code in one call, in v1's
order (sentence-transformers sorts each call by length). It uses the torch Gated DeltaNet path
and offline model snapshots, and records the snapshot revision. The frozen corpus vectors count
as proven compatible if two conditions hold for each model:

- every kind's MRR is within 0.002 of v1;
- the top-10 lists overlap v1's by at least 0.95 on average.

Otherwise `evaluate` refuses to run.

**Calibrators.** Each one is a monotone map per item kind, so within-kind order never changes
and the within-kind MRR is the ceiling for every calibrator.

1. `none`: production scores as they are.
2. `kind-zscore`: per item kind, subtract the mean and divide by the standard deviation of
   every fit-split score on that kind.
3. `kind-softmax`: per item kind, `a_k * s + b_k`, fitted by a listwise softmax over the whole
   mixed corpus. Each fit query weighs the same; its loss is the log-sum-exp of all calibrated
   scores minus the mean over its relevant items. The objective is convex, solved by Newton's
   method with `b` fixed at 0 for the first kind.

`query-zscore` (standardize each query's scores within each kind) is reported for information
and cannot be selected. Production would need every item's score per kind, and it breaks
down on kinds with only a few items. Rank fusion across kinds is not a candidate: merging
per-kind ranks ties every kind's first result, which caps MRR far below the within-kind ceiling.

**Selection (fit split only).** For each model, each of the three calibrators gets a 5-fold
cross-validated macro MRR over the fit queries. Folds are stratified by kind, seed 0, and a
fold is ranked by a calibrator fitted on the other four. The selected calibrator is the first
in the list above whose score is at least the best minus 0.005. Every calibrator is then refit
on all 400 queries. `select` writes the gate, the scores and every parameter to
[`results/bakeoff_calibrated_v1_selection.json`](results/bakeoff_calibrated_v1_selection.json),
which is committed before `evaluate` runs. `evaluate` never refits.

**Decision rules, fixed before any query was encoded:**

1. **Primary metric:** macro MRR over the four kinds on the evaluation split.
2. **One decision comparison:** OmniEVIE-4B with its selected calibrator minus
   Qwen3-VL-Embedding-2B with its selected calibrator. Paired bootstrap 95% CI, 10,000
   resamples of evaluation queries within kind, seed 0, as in `#2`. The expected CI half-width
   is about 0.03; text contributes most of the variance.
3. **Backend decision:**
   - **CI excludes 0 in OmniEVIE's favour:** OmniEVIE-4B is the better retrieval backend on
     this stand-in. The production default still stays Qwen3-VL until three things are true:
     production search applies the calibration, OmniEVIE's peak indexing VRAM fits the 16 GiB
     budget (17.5 GiB in `#2`, `#15`), and the existing GPU-lease and storage-key
     prerequisites are met. The README then records what would switch it.
   - **CI includes 0 or favours Qwen3-VL:** Qwen3-VL-Embedding-2B stays.
4. **Secondary comparisons, reported without decision weight:**
   - each model's selected calibrator vs its own `none`;
   - calibrated OmniEVIE vs uncalibrated Qwen3-VL;
   - uncalibrated OmniEVIE vs uncalibrated Qwen3-VL.

   Also reported: macro R@10 and R@1, per-kind MRR, the within-kind ceiling, the share of
   top-10 slots per item kind, and every calibrator on the evaluation split (exploratory).

Known limitations:

- **Stand-in data.** Public data stands in for the personal catalog. Fitted per-kind parameters
  depend on the corpus kind sizes and on the query mix (equal per kind here), and neither will
  match a personal catalog.
- **Same corpus.** The evaluation reuses the fit split's corpus, so it measures new queries on
  the same index, not transfer to another catalog.
- **Correlated queries.** ViDoRe queries come from a handful of documents (two PDFs in
  computer science), and several SciFact claims share an abstract. The per-query bootstrap
  therefore understates document-level uncertainty.
- **Fixed calibrators.** CIs are conditional on the fitted calibrators; fit uncertainty is not
  resampled.
- **Qwen3-VL query prompt.** To reproduce `#2` and reuse v1's frozen corpus vectors, Qwen3-VL
  runs with v1's shared-instruction encoder (`SentenceTransformerEncoder`) rather than the
  later retrieval query instruction measured separately in
  [`results/query_instruction_v1.md`](results/query_instruction_v1.md).

### Result (2026-12-16)

Reports: [`results/bakeoff_calibrated_v1.md`](results/bakeoff_calibrated_v1.md),
[`results/bakeoff_calibrated_v1.json`](results/bakeoff_calibrated_v1.json),
[`results/bakeoff_calibrated_v1_selection.json`](results/bakeoff_calibrated_v1_selection.json).

| Model | Calibration | Macro MRR | Macro R@10 | Image | Page | Video | Text | Within-kind |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| OmniEVIE-4B | `kind-softmax` (selected) | **0.857** | **0.956** | 0.960 | 0.847 | 0.791 | 0.831 | 0.867 |
| OmniEVIE-4B | `none` (production score) | 0.670 | 0.736 | 0.970 | 0.856 | 0.023 | 0.831 | 0.867 |
| Qwen3-VL-Embedding-2B | `kind-softmax` (selected) | 0.773 | 0.926 | 0.917 | 0.675 | 0.712 | 0.787 | 0.785 |
| Qwen3-VL-Embedding-2B | `none` (production score) | 0.721 | 0.911 | 0.760 | 0.598 | 0.740 | 0.787 | 0.785 |

- **Reproduction gate and selection (fit split only).** Both models passed the v1 reproduction
  gate against the frozen corpus vectors with `0.0000` per-kind MRR delta, `1.000` mean top-10
  overlap, and `100.0%` identical first relevant ranks (OmniEVIE revision `5a23e3fe`, Qwen3-VL
  revision `9f2f7e71`). On 5-fold CV over the 400 fit queries, both selected `kind-softmax`:
  OmniEVIE `0.688` (`none`) → `0.852` (`kind-zscore`) → `0.864` (`kind-softmax`); Qwen3-VL
  `0.781` → `0.781` → `0.821`. The selection file was committed before `evaluate` ran.
- **Decision comparison (rule 2): OmniEVIE-4B (`kind-softmax`) wins retrieval on this stand-in.**
  Calibrated OmniEVIE minus calibrated Qwen3-VL is **+0.084 [+0.062, +0.107]** macro MRR
  (macro R@10 **+0.030 [+0.014, +0.048]**). Both models reach within `0.012` of their
  within-kind ceilings (`0.867` and `0.785`), and calibrated OmniEVIE leads on all four kinds
  (photos `+0.043`, pages `+0.171`, video `+0.079`, text `+0.043`).
- **Why calibration mattered (secondary comparisons).**
  - Under production's normalized `gated_noise_floor_maxsim` (`none`), OmniEVIE's video MRR
    falls to `0.023` (vs `0.245` under v1's unnormalized sum) because dividing by the
    video-target query's longer instruction-prefix weight sum pushes video scores even further
    below general-query scores (`76%` photos and `1%` videos in video queries' top-10; OmniEVIE
    `none` minus Qwen3-VL `none` is `−0.051 [−0.077, −0.025]`).
  - `kind-softmax` lifts OmniEVIE by `+0.187 [+0.174, +0.200]` macro MRR (video MRR `0.023` →
    `0.791`, video share of video queries' top-10 `0.01` → `0.78`; calibrated OmniEVIE vs
    uncalibrated Qwen3-VL is `+0.136 [+0.112, +0.161]`). One trade-off: OmniEVIE's image
    queries pull videos into `49%` of top-10 slots (mostly ranks 2–10 behind the rank-1 photo,
    nudging image MRR from `0.970` to `0.960`).
  - `kind-softmax` also improves Qwen3-VL by `+0.052 [+0.039, +0.065]` (`0.721` → `0.773`),
    reducing videos in image queries' top-10 from `69%` to `28%` and raising image MRR (`0.760`
    → `0.917`) and page MRR (`0.598` → `0.675`) at a small video cost (`0.740` → `0.712`).
  - Unsupervised `kind-zscore` recovers most of OmniEVIE's loss (`0.841` macro MRR, video
    `0.706`), whereas exploratory `query-zscore` degrades both models (`0.607` and `0.408`) by
    promoting low-variance irrelevant kinds.
- **Backend decision (rule 3): production default stays `Qwen/Qwen3-VL-Embedding-2B`.**
  Calibration reverses `#2`'s retrieval ranking on this stand-in, showing OmniEVIE-4B's loss was
  miscalibration rather than retrieval quality, but the production default does not switch yet.
  Switching production search to OmniEVIE-4B requires all three prerequisites from rule 3:
  1. Production search applies per-kind score calibration (`kind-softmax` needs labelled queries
     and depends on the corpus/query mix; `kind-zscore` reaches `0.841` from unlabelled score
     statistics alone but still depends on the corpus mix).
  2. OmniEVIE's peak indexing VRAM fits the 16 GiB coexistence budget (`17.5 GiB` on mixed page
     sizes in `#2`, tracked in `#15`).
  3. OmniEVIE supports GPU yield leases and hybrid storage keys (it failed `#2`'s PCA layout
     gate on `imagenette-test` and would need a separate layout pass).

## `media-index#3` Live GPU Audio Bakeoff (pre-registered 2026-12-04)

There are no personal labelled recordings yet, so [`audio_bakeoff.py`](audio_bakeoff.py)
builds public stand-ins (seed `20261204`):

- 240 CREMA-D clips (6 emotions × 2 sexes × 20) and 192 RAVDESS speech clips
  (8 emotions × 2 sexes × 12), for gender and emotion;
- 300 Clotho clips, for sound descriptions;
- 200 LibriSpeech test-clean utterances, for ASR.

`build` reads these from `~/.cache/media-index/evals/public/` (`P` below):

```sh
P=~/.cache/media-index/evals/public
hf download --repo-type dataset myleslinder/crema-d data/crema_d.tar.gz --local-dir $P/crema-d
curl -sSfL -o $P/crema-d/VideoDemographics.csv \
  https://raw.githubusercontent.com/CheyneyComputerScience/CREMA-D/master/VideoDemographics.csv
mkdir -p $P/ravdess-audio/speech && curl -sSfL -o $P/ravdess-audio/ravdess.zip \
  "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
unzip -q $P/ravdess-audio/ravdess.zip -d $P/ravdess-audio/speech
hf download --repo-type dataset mteb/Clotho \
  data/test-00000-of-00005.parquet data/test-00001-of-00005.parquet --local-dir $P/clotho
mkdir -p $P/clotho-csv && curl -sSfL -o $P/clotho-csv/clotho_captions_validation.csv \
  "https://zenodo.org/records/4783391/files/clotho_captions_validation.csv?download=1"
hf download --repo-type dataset openslr/librispeech_asr all/test.clean/0000.parquet \
  --local-dir $P/librispeech
```

The Clotho clips are drawn from the first two parquet shards (418 clips), and their
captions come from the official v2.1 validation CSV (SHA-256 `fb036550…dfdbb88`).

Captioners:

- `MOSS-Audio-4B/8B-Instruct`, with the GitHub code at `66326e6` plus a 31-line
  transformers-5 patch, greedy decoding and one fixed English instruction;
- `Qwen3-Omni-30B-A3B-Captioner` AWQ through vLLM ([`audio_captioner_vllm.py`](audio_captioner_vllm.py)),
  audio only, with its shipped sampling and a fixed seed;
- the ParaSpeechCLAP-Combined zero-shot tagger (ParaSpeechCaps released no captioner);
- the existing deterministic acoustic caption, as the floor.

**Decision rules, fixed before any caption was generated:**

1. **Attributes (primary).** For each dataset, average gender balanced accuracy and emotion
   balanced accuracy, then average the two datasets. Free text is scored by the first gender
   word and the first non-negated emotion word ([`audio_lexicon.py`](audio_lexicon.py),
   unit-tested). Paired bootstrap CIs over clips are reported against MOSS-Audio-4B.
2. **Default captioner.** The highest primary score among models whose peak VRAM fits the
   16 GiB coexistence budget and whose real-time factor on the 15–30 s Clotho clips is
   ≤ 0.25. A model within 0.02 of the best, or whose CI against it includes 0, counts as
   tied; ties go to higher Clotho MRR, then lower VRAM. A model over budget can only be an
   opt-in separate pass. Clotho MRR (OmniEVIE over each captioner's window document) is
   the sound-description check.
3. **Native audio cross-check (`#2`).** Ovis-Omni-Embedding-3B embeds the Clotho audio
   directly and runs against the same queries. If it beats the best text pipeline and its
   CI excludes 0, a native-audio path goes to a follow-up issue. It does not replace the
   transcript and description path, which FTS5 and pause search need.
4. **ASR.** faster-whisper `large-v3` (CUDA fp16) against the current `small` CPU int8
   default, compared on WER, RTF, and the share of word timestamps that are monotonic and
   in range. The GPU default switches only if it is better on WER.

### Result (2026-12-05)

Report: [`results/audio_bakeoff_v1.md`](results/audio_bakeoff_v1.md).

| Captioner | Primary | Δ vs MOSS-4B [95% CI] | Peak VRAM | RTF (Clotho) | Clotho MRR |
|---|---:|---:|---:|---:|---:|
| ParaSpeechCLAP-Combined | **0.627** | +0.034 [+0.011, +0.057] | 3.0 GiB | 0.002 | 0.027 |
| Qwen3-Omni-30B-A3B-Captioner (AWQ) | 0.603 | +0.009 [−0.009, +0.029] | over budget | 0.013 (batch 16) | **0.301** |
| MOSS-Audio-8B-Instruct | 0.602 | +0.009 [−0.007, +0.025] | 17.2 GiB | 0.152 | 0.200 |
| MOSS-Audio-4B-Instruct | 0.593 | — | 10.0 GiB | 0.095 | 0.170 |
| Deterministic acoustic caption | 0.000 | −0.593 | — | — | 0.021 |

CIs are paired bootstraps of the primary score, resampling clips within each dataset so
both datasets keep equal weight. Chance on the primary score is about 0.32 (gender 0.5,
emotion 1/6 and 1/8); the deterministic caption names neither, so it scores 0. Peak VRAM is
`torch.cuda.max_memory_allocated` (vLLM: device memory in use), which leaves out the CUDA
context. Each Clotho query is one of the clip's five official captions (Clotho v2.1
validation CSV, `zenodo.org/records/4783391`); captioners never see the captions.

- **Default captioner (rule 2): ParaSpeechCLAP.** It has the highest primary score among the
  models within 16 GiB and RTF 0.25, and it is not tied with MOSS-4B (gap 0.034, CI excludes
  0). MOSS-8B (17.2 GiB) and Qwen3-Omni are over budget: the AWQ checkpoint is 20 GB on disk
  and vLLM held 28 GiB of the card. Production: `--audio-captioner paraspeechclap`
  (`MEDIA_INDEX_AUDIO_CAPTIONER`), vendored model code, checked against the recorded run by
  `tests/test_audio_captioner_gpu.py`, on GPU and on CPU. It is the default captioner when
  torch and transformers are installed (the `gpu` extra). It runs on the device the GPU slot
  grants with a 3.5 GiB budget (3062 MiB measured above the CUDA context, plus 15%), and
  eviction or a yield lease unloads it.
- **What the score hides.** Gender is near perfect for every model (0.95–1.00), so the
  primary score is driven by emotion, which stays close to chance for all of them
  (ParaSpeechCLAP 0.221 on CREMA-D and 0.339 on RAVDESS, against 0.167 and 0.125 chance).
  Part of ParaSpeechCLAP's edge is that it always names an emotion, while free-text
  captions name one in 80–93% of clips and a caption without one scores as wrong. On the
  clips where MOSS-8B names an emotion its accuracy matches ParaSpeechCLAP's. Scoring
  abstentions at chance would cut the gap to MOSS-4B to 0.023, just over the 0.02 tie bar.
  ParaSpeechCLAP only tags voices: on Clotho sounds it is barely above the deterministic
  caption (MRR 0.027 vs 0.021), while Qwen3-Omni (0.301) and MOSS (0.17–0.20) do describe
  sounds. No in-budget model covers both voices and sounds well (`#16`).
- **Native audio (rule 3).** Ovis-Omni-Embedding-3B on raw Clotho audio reaches MRR 0.225,
  below the best text pipeline (0.301), so no native-audio follow-up is triggered. Its
  near-chance #2 results suggest the reconstructed prompt is at fault (`#12`).
- **ASR (rule 4): `small` stays; it now runs on the GPU.** WER 3.40% for `small` on CPU int8
  vs 9.63% for `large-v3` on CUDA fp16, so the model does not switch. large-v3 fell into
  repetition loops on 10 of 200 utterances (the hypothesis repeats the sentence or adds
  unrelated text); without them it is still 4.2%. All word timestamps were monotonic and in
  range. WER uses a simple lowercase normalizer, not Whisper's English normalizer, so British
  spellings and digits count as errors for every configuration. `small` on CUDA fp16, added
  after the decision once audio moved onto the GPU slot (marked † in the report), scores
  3.15% WER, −0.24 pp against CPU int8 (paired bootstrap 95% CI −0.88 to +0.20 pp, so no
  difference): 159 of 200 hypotheses are identical, and most of int8's extra errors come
  from one utterance where it repeats the sentence, so `small` loops too, if rarely. RTF
  0.018 (warm-up included; 0.017 without), 9× faster than CPU int8, with a 1312 MiB process
  peak (nvidia-smi every 50 ms, CUDA context included), recorded in the run metadata.
  Production: `--asr small` (`MEDIA_INDEX_ASR`), the default when faster-whisper imports
  (the `audio` extra), on the device the GPU slot grants, budgeted at 1536 MiB. ctranslate2
  4.9 loads `libcublas.so.12`, which the CUDA 13 torch build does not ship, so the `audio`
  extra pulls `nvidia-cublas-cu12` and the backend preloads it after torch (cuDNN comes from
  torch). The large-v3 run used `LD_LIBRARY_PATH` instead; the small CUDA run used the
  preload.
- Clotho MRR embeds each window document with OmniEVIE-4B, as pre-registered, although
  `#2` selected Qwen3-VL-Embedding-2B.

## Extending for `media-index#2` (Full 4-Modality Bakeoff)

`#2` plugs multi-vector and 4-modality encoders (`tencent/OmniEVIE-4B` in 64D
`mu_avg`, 2048D mean-pool, and MUVERA FDE modes; `tencent/WeMM-Embedding-4B`;
`Ovis-Omni-Embedding-3B`) into `CandidateSpec` / `evaluate_split_quality` /
`benchmark_candidate_hardware` alongside screenshots, PDFs, audio, and video
queries, reusing the exact `viewer/docs/pca.md` deterministic float64 3D PCA
projection and RTX 5090 VRAM/latency protocol established here.
