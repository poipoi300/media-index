# `media-index` Embedding Evaluations (`evals/`)

Reproducible benchmark harness for selecting and verifying `media-index` embedding
backends. Starts with the image-layout sub-gate (`poipoi300/media-index#6`) and is
structured so the full 4-modality bakeoff (`poipoi300/media-index#2`) extends the
same dataset split, deterministic 3D PCA evaluator, and hardware timing harness.

The [V-JEPA 2.1 video evaluation protocol](vjepa_protocol.md) records the shared
video cohort, offline scoring command and adoption gates for `#28`.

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
  Blackwell, and torch 2.10 ships Triton 3.6. With it, one 29-token sentence repeated four
  times in an unpadded batch has a minimum per-token cosine of 0.992 to the sentence alone,
  against 0.9996 on the torch path. The evals therefore block it (`--gdn-kernel torch`) and
  use transformers' reference implementation. `causal_conv1d` is not installed (torch
  fallback). [`omnievie_batch_parity_v1`](results/omnievie_batch_parity_v1.md) reproduces
  that probe and records baselines on the public inputs (`media-index#67`).
- **Audio captioner venv:** vLLM `0.34.0` (torch `2.14.0+cu130`, transformers `5.22.2`) in
  its own environment for Qwen3-Omni-30B-A3B-Captioner AWQ.

## Socket protocol v2 acceptance (`media-index#18`)

`protocol_v2_acceptance.py` proves protocol v2 end to end without models or private files. It
writes 50,000 distinct synthetic files (10,000 each of image, video, audio, PDF and document),
runs the real daemon in its own process with a deterministic CPU encoder (1536-D shared visual
space, 1152-D distinct audio space), and checks through `MediaIndexClient` that:

- one `embed_paths(binary=True)` reply streams every vector, more than 256 MiB of raw float32,
  bit for bit, while the same request inline is refused with `response_too_large`;
- after 1% of the files are replaced at the same path (half renamed over, half rewritten in
  place with the same size and mtime), resending every digest as a list re-embeds exactly the
  replaced files;
- v1 commands keep their v1 replies, and the last pre-v2 daemon (`git archive 7719f24`)
  answers `hello` with `unknown_command`, the client's cue to fall back to v1;
- the daemon and client together stay under 4 GiB peak RSS.

```sh
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 -p CPUQuota=200% -- \
    taskset -c 0,1 uv run python evals/protocol_v2_acceptance.py \
    --workdir /var/tmp/mi-v2-accept \
    --report evals/results/protocol_v2_acceptance_v1.json
```

`uv run pytest tests/test_protocol_v2_acceptance.py` runs the same checks on 500 files against
a 512 KiB JSON cap; `MEDIA_INDEX_RUN_ACCEPTANCE=1` adds the full run. The recorded run is in
[`results/protocol_v2_acceptance_v1.md`](results/protocol_v2_acceptance_v1.md).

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
The original bakeoff could not score video spans because QVHighlights is gated.
See the [known-film MomentBench diagnostic](#media-index14-video-timestamp-localization).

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
  does not hold here. Follow-up diagnostic (`#11`, [`omnievie_localization_eval.py`](omnievie_localization_eval.py),
  report [`results/omnievie_localization_v1.md`](results/omnievie_localization_v1.md)) verified
  zero call-site divergence against `omnievie 1.0.0`, fetched the public FDA Quick Start slide
  (`python evals/omnievie_localization_eval.py --fetch-demo`), and isolated the cause to
  spatially non-contiguous ST-HAC Ward clusters inflating axis-aligned boxes past 5% (median
  25 disconnected components, fill ratio 0.014 at `max_image_tokens=4096`), compounded by
  `omnievie 1.0.0` overriding `processor_config.json`'s 1,024-token pixel cap with 4,096 tokens
  (~29:1 vs ~8:1 compression). Even at 1,024 tokens, all official-API configs fail the
  pre-registered usability gate and trail the page-center baseline.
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
- **Ovis** scores near chance on every kind. The later token audit found incorrect pooling
  in mixed-length batches. See the #12 reproduction protocol below.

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

## `media-index#12` Ovis last-token reproduction (protocol fixed before GPU inference)

The Ovis author confirmed that the training template uses the same default system message,
empty assistant turn, and final `<|endoftext|>` token as the old adapter. Transformers 5.17
left-pads in `Qwen2_5OmniProcessor` even when the tokenizer is set to right padding. The old
mask-sum offset selected another token for 344 of 400 mixed-bakeoff queries and 254 of 300
Clotho queries. Selecting the last attended position produced `<|endoftext|>` on every query
in the offline token audit. [Author confirmation](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B/discussions/1#6b06b0164bfae2f39a0d1248)

1. Use native 2048-D Ovis weights from `ATH-MaaS/Ovis-Omni-Embedding-3B` at
   `9726d1ad56420a07ba745aafaf5d7030963cda4e` (Apache-2.0). The model and processor file
   identities match the September public release `431718635cc484166bec806c9e5e0dabd39a73ba`.
   The leaderboard identifies the same model release by name and does not publish a weight
   revision. Its September submission reports 979/1,000 NSynth Hit@1 and the August v0.1
   submission is a distinct model. Score-file SHA-256 is
   `4eac4dba823728aa0db1911bbaa9cf39eae46c2bf6787cbb1bb280963799eea5`.
   [Checkpoint](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B/tree/9726d1ad56420a07ba745aafaf5d7030963cda4e) ·
   [September score](https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard/blob/43a1430e346c025fc7538ca1d10c6258e3d91913/scores/Ovis-Omni-Embedding-v1-3B.json) ·
   [August score](https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard/blob/891ccc526b308a1dd144649e8f667c219742ca41/scores/Ovis-Omni-Embedding-v0.1-3B.json)
2. Use all 1,000 test clips, the ordered ten candidate labels and the official relevance
   judgments in `audio_tasks/NSynth.tar` from `VLM2Vec/MMEB-V3` at
   `4a5560b2b64384204b6fea8a82ea986eba51f5aa`. Archive SHA-256 is
   `69baad51808235e8b54c7e543e89cdf34dea0e689d5727113eb66c81f25a748d`. Original NSynth
   audio is CC BY 4.0 (Engel et al., Magenta). Materialize the same PCM16 signal as the
   task loader. Put the official instrument-recognition instruction after the query audio
   block in the user turn and encode the candidate labels using the default system prompt.
   The paper describes pairing the task instruction with the query and does not specify
   its NSynth message placement. [Archive](https://huggingface.co/datasets/VLM2Vec/MMEB-V3/blob/4a5560b2b64384204b6fea8a82ea986eba51f5aa/audio_tasks/NSynth.tar) ·
   [Dataset and license](https://magenta.withgoogle.com/datasets/nsynth#license) ·
   [Task loader](https://github.com/TIGER-AI-Lab/VLM2Vec/blob/2638a8413fda4b98668a29ea763b4898814bfea7/src/data/eval_dataset/audio_cls_dataset.py) ·
   [Instructions](https://github.com/TIGER-AI-Lab/VLM2Vec/blob/2638a8413fda4b98668a29ea763b4898814bfea7/src/data/eval_dataset/audio_instruction_utils.py) ·
   [Ovis evaluation protocol](https://arxiv.org/html/2609.25165v1#S5.SS1)
3. Score dot products of normalized last-token vectors against all ten labels. Pass if
   all 1,000 queries have finite scores and Hit@1 is within 20 hits of 979/1,000 (two
   percentage points). Run the fixed configuration once. If it passes, rerun Ovis on the
   original #2 mixed corpus (4,770 items and 400 queries) and on the original #3 Clotho
   corpus (300 clips and 300 queries). Keep the original prompts and ranking rules so the
   reruns isolate the pooling correction. Use the historical rankings for paired comparison.

The Ovis loader uses local safetensors and the stock Transformers processor and thinker.
Cache the pinned checkpoint's safetensors and processor/configuration files before running.
Extract `nsynth-1k/eval/{query,qrels,corpus_labels}.parquet` from the checksum-verified archive.
Use the GPU evaluation environment above and choose new output directories for the conditions.

```sh
EVALS=~/.cache/media-index/evals
P=~/.cache/media-index/venvs/gpu-eval/bin/python
NEW=$EVALS/runs/ovis-last-token-v1
HF_HUB_OFFLINE=1 $P evals/ovis_nsynth.py \
  --task-dir /path/to/nsynth-1k/eval --run-dir "$NEW" &&
HF_HUB_OFFLINE=1 $P evals/run_bakeoff.py \
  --dataset "$EVALS/public-bakeoff-v1/dataset.json" --run-dir "$NEW/mixed" \
  --models ovis-omni-3b-last-token-v1 --nsynth-run-dir "$NEW" &&
HF_HUB_OFFLINE=1 $P evals/audio_bakeoff.py native-ovis \
  --run-dir "$NEW/clotho" --nsynth-run-dir "$NEW"
```

The corrected conditions bind checkpoints to the input manifests and encode from verified
temporary copies of the media, so an input replacement cannot mix vectors into the checkpoint.
Their keys are `ovis-omni-3b-last-token-v1` and `ovis-native-audio-last-token-v1`. The original `ovis-omni-3b`
mixed runner and `retrieval` subcommand replay the historical Ovis conditions. The corrected
mixed condition publishes ranks with completion metadata in its `result.json`. The corrected
native command does not read or rewrite the archived captioner or ASR caches.

See the [NSynth reproduction and original retrieval reruns](results/ovis_last_token_v1.md).

## `media-index#14` Video Timestamp Localization

This fixed-cohort diagnostic gives OmniEVIE-4B each query’s target film and asks for its
highest-ranked time span. Use these results to assess known-film localization accuracy independently
of corpus retrieval, abstention, and production backend selection. The films are real Blender
open movies. MomentBench's [model-annotated spans and queries](https://github.com/mixpeek/momentbench/blob/f5c39a6ffe9a9d104e59a0f8366e55d70421d160/docs/labels.md)
await human review. Thirty-one of the 96 labels were edited after an earlier cross-check. Prior
model exposure to these public films and labels is unknown.

**Source.** Use MomentBench at `f5c39a6ffe9a9d104e59a0f8366e55d70421d160`, with its
[scored film queries](https://github.com/mixpeek/momentbench/blob/f5c39a6ffe9a9d104e59a0f8366e55d70421d160/data/queries/scored/film_v0.2_scored.json),
[asset manifest](https://github.com/mixpeek/momentbench/blob/f5c39a6ffe9a9d104e59a0f8366e55d70421d160/data/corpus_manifests/sample_manifest.json),
and [licenses and attribution](https://github.com/mixpeek/momentbench/blob/f5c39a6ffe9a9d104e59a0f8366e55d70421d160/ATTRIBUTION.md).
Place the two JSON files at the data directory root, with the five exact movie files under
`videos/` using the manifest filenames. The [public dataset mirror](https://huggingface.co/datasets/Mixpeek/momentbench/tree/36b851acba1a287eb757cf87dad221d3aa684a62/videos)
serves the files directly, with the same SHA-256 as the manifest's originals. The runner checks
both JSON hashes and every movie hash locally before opening a video. It uses video frames and
query text. The Tears of Steel soundtrack has its own CC BY-ND 3.0 terms.

| Film | Positives | Credits and film license |
| --- | ---: | --- |
| Big Buck Bunny | 12 | Blender Foundation, CC BY 3.0 |
| Sintel | 17 | Blender Foundation, CC BY 3.0 |
| Tears of Steel | 35 | Blender Foundation, CC BY 3.0 |
| Elephants Dream | 23 | Blender Foundation, Netherlands Media Art Institute and Orange Open Movie Project, CC BY 2.5 |
| Cosmos Laundromat: First Cycle | 9 | Blender Foundation and Gooseberry Project, CC BY |

The [Gooseberry project](https://gooseberry.blender.org/sharing/) publishes CC BY 3.0 terms.
MomentBench credits its verified copy under CC BY 4.0. Both sources confirm an attribution
license. The diagnostic uses only the manifest-confirmed CC BY films and keeps all scored
public positives that have their gold intervals in one of those films. All 96 included queries
have one interval. The two films with pending rights and the no-answer rows are outside this
cohort. Sort rows by query ID and use the gold `t_in` and `t_out` in full-film seconds.

**Pre-registered protocol (2026-12-17).** Use the official OmniEVIE deploy keyframe/fill sampler
with container duration and 60-second windows. Restrict seeks to the visible duration. All five
pinned movies have a zero-based timeline. Encode the visual frames with native 64-D video tokens
and cache ST-HAC centroids and their temporal group assignments. Use the video-target text prompt,
QueryGate, quantized centroid matches, the upstream 0.38 noise floor and its augmentation-token
mask to compute a single evidence curve across the full film. Start at the earliest highest
positive peak and extend through adjacent groups with heat at least 80% of that peak. Map groups
to seconds using the centers of successive pairs of decoded presentation timestamps, repeating
the final timestamp in an odd window. Group boundaries are the midpoints between consecutive
pair centers, including across windows, with edges at zero and the visible film duration. Zero
heat yields no prediction. Prediction uses the query text and the supplied film.

The primary metric is micro R@1 at tIoU ≥ 0.50, with R@1 at ≥ 0.70 and mean tIoU as secondary
measures. A missing prediction or failed row stays in the denominator as a miss. Report results
and counts by film and query tier. Tier 2 includes 25 dialogue-and-visual queries, although the
model sees frames alone. Compare with a query-independent 7.5-second span centered using the
manifest duration, where 7.5 seconds is two nominal 16-per-minute sample spacings. Also report
the maximum IoU obtainable by any contiguous span on the same timing grid as a retrospective
ceiling. The oracle reports its coverage and scores only queries with an available timing grid.
Use a single fixed pass with the cohort and rules above for this accuracy diagnostic.

Run with the GPU evaluation environment above, FFmpeg and the local OmniEVIE-4B snapshot
`5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2` (Apache-2.0). The runner verifies the SHA-256 of its
weights, gate and input configurations, uses BF16 and the torch Gated DeltaNet path, and sets the
run directory key from the source, model, decoder, runtime and runner fingerprints. Checkpoints
are written on a 120-second budget and at film boundaries. Each film's predictions are saved
before scoring.

```sh
P=~/.cache/media-index/venvs/gpu-eval/bin/python
DATA=~/.cache/media-index/evals/momentbench-film-v1
SNAPSHOT=~/.cache/huggingface/hub/models--tencent--OmniEVIE-4B/snapshots/5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 "$P" -I evals/run_bakeoff.py \
  --video-localization "$DATA" --video-model-snapshot "$SNAPSHOT" \
  --run-dir ~/.cache/media-index/evals/runs/momentbench-film-v1 \
  --report evals/results/video_localization_v1
```

### Result (2026-12-17)

OmniEVIE-4B reached **3/96** at tIoU ≥ 0.50 and **2/96** at tIoU ≥ 0.70, with mean
tIoU 0.096. The centered span reached 1/96 at both thresholds. The oracle on the
same timing grid reached 52/96 and 23/96. The grid limits attainable recall, and
the model missed many moments that the grid could represent. All 96 queries
produced a prediction with zero processing errors.
[Run report](results/video_localization_v1.md) · [Per-query results](results/video_localization_v1.json)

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

## `media-index#17` Whisper Repetition Loops (pre-registered 2026-12-16)

In `#3`, large-v3 on the GPU transcribed most utterances correctly and then decoded the
trailing audio again, with its own text as the prompt, repeating the last clause or sentence
(or, once, "in the name of Jesus Christ the Father and the Son and the Holy Spirit…").
[`asr_loops.py`](asr_loops.py) tries the issue's three remedies on the same 200 LibriSpeech
utterances and references, through the production `FasterWhisperAsrBackend.transcribe` (word
timestamps, VAD filter). A `DecodeProbe` stands in for the loaded model to add the condition's
options to that call and to record each segment's decoding temperature; production code is
unchanged.

```sh
# gpu-eval venv; one GPU job at a time
HF_HUB_OFFLINE=1 python evals/asr_loops.py run-all
python evals/asr_loops.py report --out evals/results/asr_loops_v1
```

**Conditions**, all CUDA float16: {`large-v3`, `large-v3-turbo`} × `condition_on_previous_text`
{True (production), False} × `hallucination_silence_threshold` {None (production), 2.0 s},
each with seeds 0, 1 and 2 (`ctranslate2.set_random_seed` before the model loads; faster-whisper
samples only when a window's output compresses above 2.4 or scores below −1 and it re-decodes at
a higher temperature). Weights: `Systran/faster-whisper-large-v3` @ `edaa852` and
`mobiuslabsgmbh/faster-whisper-large-v3-turbo` @ `0a363e9` (MIT, the CTranslate2 conversion of
`openai/whisper-large-v3-turbo` that faster-whisper 1.2.1 maps `large-v3-turbo` to; `model.bin`
SHA-256 `e76620f8…c018da`). Each run is one process. Its rows are written per utterance and the
file is renamed when the run completes. An interrupted run restarts instead of resuming, because
the sampler state carries from one utterance to the next.

**Loop**, on words from the `#3` normalizer with quote marks stripped from their ends (so a
stray `'` is not a word), fixed before the runs:

- `repeat`: a word 4-gram occurs at least twice in the hypothesis and more often than in the
  reference;
- `runaway`: the hypothesis is at least max(5, ⌈25%⌉ of the reference) words longer;
- `appended`: at least 3 words follow the end of the reference in a minimum-edit alignment.

On the cached `#3` runs this flags 14 of 200 large-v3 hypotheses (13 repeating/runaway plus 1
`appended`-only ending "…what it should be To be continued...", vs the issue's informal "10" under
an unstated rule), 1 for small on CPU int8 (the repeat the `#3` result mentions) and 0 for small
on CUDA. Every utterance without a
loop in those runs ends with 0 or 1 inserted words. The report lists every flagged utterance and
every unflagged one above 20% WER, so the count can be audited. 1 or 2 words after the end of
the reference are counted separately as *short appends*, a diagnostic outside the bar: large-v3
has 31 in `#3`, 25 of them a lone "you", against 2 and 1 for small (misheard last words).

**Decision rule** (the issue's bar, made exact): a configuration meets it if, in each of its
three seeds, all 200 utterances are transcribed without an exception, the corpus has at most 139
word errors (small on CPU int8 in `#3`, WER 3.40%), no utterance loops, and every word timestamp
is monotonic and in range. Every configuration that meets it is recorded, and the one with the
lowest mean WER is named best on this set. Paired bootstrap CIs against small are descriptive:
they are not adjusted for picking the best of eight, so no configuration is called better than
small. If no configuration meets the bar but one would with the quote-aware normalizer (small on
CPU int8 scores the same 139 either way), the report says so and names the miss a normalizer
artifact. This is one selected set of 200 read-speech utterances, so nothing here changes a
production default.

**Harness checks**, also fixed before the runs: the production decode (large-v3, True, None)
must loop on at least 5 utterances in every seed, and its hypotheses should equal the `#3` run's
wherever no segment was sampled. Hypotheses should differ across seeds only where a segment
was sampled. The report also counts how many hypotheses the 2.0 s threshold changed. With production
`vad_filter=True` (`min_silence_duration_ms=2000`, `speech_pad_ms=400`, chunks joined before
decoding), no pause of 2 s or more reaches the decoder on any input (short clips or long
recordings): silences of 2 s or more shrink to ~0.8 s, so a 2.0 s threshold acts only through
its window-edge clauses on anomalous segments. Testing its pause clauses requires a threshold
under ~0.8 s or `vad_filter=False`.

**Reported beside the bar:** ΔWER against small on CPU int8 and against small on CUDA fp16 (what
production runs: 3.15% WER, RTF 0.017 in `#3`), loops per seed, sampled utterances, WER with
quote marks stripped from word ends (the `#3` normalizer keeps them, so large-v3's nested quotes,
`"'So it is,' said Anders.`, cost 2 errors on a correct 5-word transcript), WER without looping
utterances, short appends, hypotheses with digits (references spell numbers out), RTF without
the first utterance (one pass per seed, descriptive), and peak process VRAM. CIs resample
utterances; the 200 come from 40 speakers, so they are somewhat narrower than a speaker-level
bootstrap would give.

### Result (2026-12-16)

Report: [`results/asr_loops_v1.md`](results/asr_loops_v1.md). 24 runs at harness commit
`ecacaea`, one process each, 20 minutes on the RTX 5090 with sibling jobs sharing the card at
times (flagged next to RTF).

| Configuration (CUDA fp16) | WER % mean [min, max] | Loops per seed | Short appends | ΔWER pp vs small CPU int8 | ΔWER pp vs small CUDA | Peak VRAM MiB | Bar |
|---|---:|---:|---:|---:|---:|---:|:---:|
| turbo, `condition_on_previous_text=False`, threshold 2.0 | **2.09** [2.08, 2.10] | 0 / 0 / 0 | 2 / 2 / 1 | −1.30 [−2.05, −0.66] | −1.06 [−1.56, −0.57] | 2720 | yes |
| turbo, production decode | **2.10** [2.10, 2.10] | 0 / 0 / 0 | 2 / 2 / 2 | −1.30 [−2.04, −0.65] | −1.05 [−1.56, −0.56] | 2720 | yes |
| turbo, threshold 2.0 | **2.10** [2.10, 2.10] | 0 / 0 / 0 | 2 / 2 / 2 | −1.30 [−2.04, −0.65] | −1.05 [−1.56, −0.56] | 2720 | yes |
| turbo, `condition_on_previous_text=False` | **2.14** [2.10, 2.22] | 0 / 0 / 1 | 2 / 2 / 1 | −1.26 [−2.01, −0.60] | −1.01 [−1.54, −0.51] | 2720 | no |
| large-v3, `condition_on_previous_text=False` (± threshold) | **4.06** [4.06, 4.06] | 10 / 10 / 10 | 27 | +0.66 [−0.29, +1.53] | +0.90 [+0.19, +1.63] | 4576 | no |
| large-v3, production decode (± threshold) | **9.89** [9.36, 10.51] | 13 / 14 / 15 | 30–31 | +6.50 [+3.18, +10.22] | +6.74 [+3.49, +10.38] | 5664 | no |

For reference, `#3` scored small at 3.40% on CPU int8 (1 loop) and 3.15% on CUDA fp16 (0 loops,
1312 MiB). CIs are unadjusted paired bootstraps (see above).

- **The bar is met by large-v3-turbo, and the model swap is what does it.** Turbo with the
  production decode options meets it (86 of 4090 words wrong in every seed, against small's
  139), as do two of its three decode variants. Turbo with `condition_on_previous_text=False` alone
  misses it by one loop in one seed. The lowest mean WER, turbo with both options, is within one
  word error of turbo with production decoding, which is no difference on this set. RTF was about
  0.015 for every turbo run against 0.017 for small on CUDA in `#3`, but that is one pass per
  seed on a busy host and is not a speed claim.
- **No loop in three seeds is not "never loops".** In every turbo configuration the tail of one
  utterance (`2961-960-0000`) fails faster-whisper's log-probability check at temperature 0 and is
  re-decoded by sampling. Most draws append a lone "you" or "Yes." (a short append). One, with
  `condition_on_previous_text=False` and seed 2, appended "We'll see you next time. Thanks."
  The 2.0 s threshold removed that segment in the same seed.
- **`condition_on_previous_text=False` does not fix large-v3.** Without its own text as the
  prompt, large-v3 stops repeating itself and instead ends 10 utterances with "Thank you for
  watching.", "Thanks for watching!" or "We'll be right back.", every seed alike, at temperature
  0. WER falls from 9.89% to 4.06%, still above small.
- **`hallucination_silence_threshold=2.0` changed no large-v3 hypothesis** in any seed, and
  one turbo hypothesis (above). With production VAD (`min_silence_duration_ms=2000`,
  `speech_pad_ms=400`, chunks joined before decoding), no pause of 2 s or more reaches the decoder
  on any input, so a 2.0 s threshold can act only at window edges (which is how it dropped the one
  turbo tail). That null result carries over to long recordings under production VAD; testing the
  pause clauses in `#35` requires a threshold under ~0.8 s or `vad_filter=False`.
- **Harness checks passed.** The production decode looped on 13, 14 and 15 utterances (at least
  5 required) and matched the `#3` hypothesis on 190 of 191, 190 of 191 and 190 of 190
  utterances decoded at temperature 0. The one mismatch, `4970-29093-0004` (`#3` appended "To be
  continued..."), re-decodes its tail by sampling on every run (log probability −1.19 at
  temperature 0, per faster-whisper's debug log); the sampled text was dropped in these runs, so
  the probe saw no sampled segment. Every hypothesis that differs across seeds has a sampled
  segment.
- **What this does not show.** This is the 200-utterance set the configurations were picked
  on, read speech only, with large-v3's loop failure as the selection criterion. Production keeps
  small; switching the GPU default to turbo needs held-out audio first (`#35`).

## `media-index#16` Sound-Description Pass Evaluation (pre-registered 2026-12-16)

`#3` selected `ParaSpeechCLAP-Combined` as the default voice captioner (primary attribute
score `0.627`, 3.0 GiB), but it tags voices only and scores near chance on Clotho
text-to-audio retrieval (`MRR 0.027` vs `0.021` for the deterministic floor and `0.0209`
random expectation `H_300/300`; note `#16`'s issue body cited the earlier pre-official-CSV
numbers `0.024 / 0.027 / 0.187 / 0.202 / 0.305` — the authoritative `#3` official-CSV numbers
from [`results/audio_bakeoff_v1.md`](results/audio_bakeoff_v1.md) are `0.027 / 0.021 / 0.170 / 0.200 / 0.301`).

[`audio_sound_pass.py`](audio_sound_pass.py) evaluates adding a sound-description pass next to
the voice tags without dropping the existing voice tags, using disjoint run storage under
`~/.cache/media-index/evals/runs/audio-sound-pass-v1/` and reading the `#3` bakeoff dataset
and cached caption outputs read-only.

**Dataset, honesty disclosure, and held-out check:**

- **Selection-set comparison (reused `#3` clips, seed `20261204`):** 300 Clotho evaluation
  clips (1 held-out official v2.1 validation caption per clip as query; SHA-256 manifest
  verified) plus 240 CREMA-D and 192 RAVDESS speech clips (732 clips total; zero dropped
  examples). Because `#3` already inspected these 300 Clotho clips when ranking captioner
  families, headline selection-set numbers are disclosed as optimistic for model selection and
  primarily test (a) combining ParaSpeechCLAP + sound captions inside one production window
  document, and (b) retrieval under the production `Qwen/Qwen3-VL-Embedding-2B` embedder.
- **Held-out Clotho check (out-of-sample):** the two cached Clotho parquet shards
  (`test-00000` and `test-00001`, 418 clips total) contain **118 untouched Clotho clips** not
  in `#3`'s 300-clip sample. Once the in-budget candidate is selected, it is scored once on
  those 118 held-out clips (0 overlap with the 300-clip set, deterministic 1-of-5 query draw
  with `SEED = 20261204`) alongside `paraspeechclap` alone and `moss-4b` alone.

**Systems compared (all rendered via production `format_audio_window_document` with `transcript=""`):**

- Floor & baseline: `deterministic`, `paraspeechclap`
- In-budget additive candidate: `paraspeechclap+moss-4b`
- Over-budget additive references: `paraspeechclap+moss-8b`, `paraspeechclap+qwen3-omni-captioner`
- Sound-only ablations: `moss-4b`, `moss-8b`, `qwen3-omni-captioner`

Combined captions place ParaSpeechCLAP's voice sentence first, followed by
`Audio description: <sound caption>` (`combine_voice_and_sound_caption`), with internal
whitespace collapsed to single spaces. Production `MossAudio4BCaptioner` locks to `#3`'s exact
`MOSS_PROMPT` (which covers both speech context and background sounds/music) and greedy
decoding (`do_sample=False`, `num_beams=1`, `max_new_tokens=512`, `enable_time_marker=True`)
so cached `#3` outputs match production. Like `#3`, Clotho retrieval sets `transcript=""`
(omitting Whisper transcripts); this eval-vs-production simplification is disclosed.

**Metrics (10,000-resample paired bootstrap 95% CIs, `SEED = 20261204`, conservative tie-against-target ranks):**

1. **Primary sound-retrieval metric:** Clotho text→audio **MRR** (secondary: R@1, R@10; also
   all-5-captions 1,500-query sensitivity check with clip-clustered bootstrap) embedded with
   the production default `Qwen/Qwen3-VL-Embedding-2B` (`DOCUMENT_TEXT_INSTRUCTION = "Represent the user's input."`
   for window documents, `QWEN3_VL_QUERY_INSTRUCTION = "Retrieve images relevant to the user's query."`
   for queries, asserting `truncated_count == 0` at `max_length = 2048`). A diagnostic row
   also checks symmetric `DOCUMENT_TEXT_INSTRUCTION` for queries.
2. **Continuity cross-check:** Clotho MRR / R@1 / R@10 embedded with `tencent/OmniEVIE-4B`
   (`--gdn-kernel torch` / `sys.modules["fla"] = None`), asserting exact reproduction of the
   five `#3` single-system scores.
3. **Voice-attribute preservation (CREMA-D + RAVDESS):**
   - **Falsifiable dense-space preservation metric:** zero-shot cosine classification of the
     full rendered `format_audio_window_document(...)` text under `Qwen/Qwen3-VL-Embedding-2B`
     against fixed pre-registered attribute prompts (`"A female voice is speaking."` /
     `"A male voice is speaking."`, and `"A speaker with an <emotion> tone."` for each label
     in `DATASET_EMOTIONS`), aggregated by the `#3` balanced-accuracy primary formula with both
     clip-level and actor-clustered paired bootstrap 95% CIs. (Left-to-right lexicon scoring
     on concatenated strings is tautologically non-decreasing when voice tags come first, so
     it is reported only as a diagnostic alongside `#3`'s structured argmax `0.627` and
     span-level `{voice}` vs `{sound}` contradiction rates.)
4. **Combination dilution diagnostic:** `ΔMRR = MRR(paraspeechclap+X) - MRR(X)` with 95% CI
   for all three sound captioners on both embedders; a loss larger than `0.05` MRR is flagged
   as a known limitation / speech-gating follow-up.
5. **Production fidelity, VRAM, and speed (`verify-prod`, RTX 5090, `HF_HUB_OFFLINE=1`):**
   - Vendored `MossAudio4BCaptioner` (zero `trust_remote_code`) + `ParaSpeechClapCaptioner`
     run offline on 16 deterministically stratified clips (8 Clotho including the longest
     ~30 s clips, 4 CREMA-D, 4 RAVDESS; `SEED = 20261204`) using `audio_bakeoff.decode`, plus
     a separate parity check against production `decode_audio_mono_16k`.
   - Fidelity bar: 0 errors, 0 empty captions, `ParaSpeechClapCaptioner` exact caption match
     and `max_abs(scores) < 1e-4`; `MossAudio4BCaptioner` `Qwen3-VL-Embedding-2B` cosine
     against cached `#3` captions median ≥ `0.95` and min ≥ `0.85` (exact-match rate reported).
   - VRAM bar: `nvidia-smi` process peak VRAM (50 ms polling, including load and worst-case
     30 s clip) for the co-resident audio captioner pair (`ParaSpeechCLAP + MOSS-4B`) ≤
     `16,384 MiB` (16 GiB). Log `torch.cuda.max_memory_allocated()`, `max_memory_reserved()`,
     single-model delta above CUDA context (to calibrate `MOSS_4B_PEAK_VRAM_MIB` with +15%
     margin), and the full co-resident daemon budget (`Qwen3-VL-2B + Whisper small +
     ParaSpeechCLAP + MOSS-4B + headroom`).
   - Speed bar (descriptive, following `benchmark-checklist`): Clotho median RTF ≤ `0.25`
     across 5 timed runs after warmup (`torch.cuda.synchronize()` before start/stop, polling
     competing GPU/CPU load and Xid faults, reporting median, range, generated tokens/s vs
     RTX 5090 bandwidth ceiling, end-to-end window pipeline share, and limiter from a
     separate unreported profile).

**Pre-registered decision rules (fixed before running any `#16` evaluation):**

1. **In-budget CLI-selectable sound pass (`--audio-sound-captioner moss-4b`, env `MEDIA_INDEX_AUDIO_SOUND_CAPTIONER`):**
   `paraspeechclap+moss-4b` is adopted as an opt-in CLI-selectable sound pass (keeping
   `--audio-sound-captioner none` as the fast ~12 GiB default) iff ALL four bars hold:
   - Audio-pair `nvidia-smi` process peak VRAM ≤ `16,384 MiB`, runs offline in
     `media-index[gpu]` with zero `trust_remote_code`, and passes the `verify-prod` fidelity
     and Clotho median RTF ≤ `0.25` bars.
   - Clotho MRR beats `paraspeechclap` alone by ≥ `+0.10` with 95% CI excluding `0` on **both**
     `Qwen/Qwen3-VL-Embedding-2B` and `tencent/OmniEVIE-4B`.
   - Dense-space voice-attribute primary score on CREMA-D + RAVDESS drops by ≤ `0.02` vs
     `paraspeechclap` alone (or 95% CI lower bound ≥ `-0.03`), and ParaSpeechCLAP's voice
     sentence remains verbatim in the window document.
   - On the 118 untouched held-out Clotho clips, `paraspeechclap+moss-4b` beats
     `paraspeechclap` alone with 95% CI excluding `0` on `Qwen/Qwen3-VL-Embedding-2B`.
2. **Over-budget Qwen3-Omni reference:** `qwen3-omni-captioner` (~28.7 GiB in a separate vLLM
   venv) is ineligible for the in-budget in-process pass. If `paraspeechclap+qwen3-omni-captioner`
   beats `paraspeechclap+moss-4b` by ≥ `+0.05` Clotho MRR (95% CI excluding `0` on
   `Qwen3-VL-Embedding-2B`), record it as a quantified follow-up for a separate opt-in vLLM
   pass rather than adding a vLLM process manager inside `#16`.
3. **Failure fallback:** if `paraspeechclap+moss-4b` fails any bar in Rule 1, record the
   failure honestly in [`results/audio_sound_pass_v1.md`](results/audio_sound_pass_v1.md) and
   do not claim a passing sound pass.

### Result (2026-12-16)

**Pre-registered Rule 1 verdict: `FAIL` (sole failing bar: `fidelity_zero_errors_and_cosine`
against `#3`'s zeroed-PE cache; all retrieval, attribute, VRAM, RTF, and held-out bars pass).**

Report: [`results/audio_sound_pass_v1.md`](results/audio_sound_pass_v1.md)
([JSON](results/audio_sound_pass_v1.json)).

> **Cache provenance disclosure:** The selection table below (300 Clotho clips, `#3`-cache dense
> attributes, and Rule 2's `+0.115` Qwen3-Omni gap) scored `#3`'s cached `captions-moss-4b.jsonl`
> and `captions-moss-8b.jsonl`, which were generated with zeroed `SinusoidsPositionEmbedding`
> (`inv_timescales = 0` under `transformers 5.17.0`). Rule 2's `+0.115` lead therefore compares
> working Qwen3-Omni against zeroed-PE MOSS-4B and is likely overstated. Out-of-sample Clotho
> (118 held-out clips), dense voice-attribute preservation (all 432 CREMA-D + RAVDESS clips),
> VRAM, RTF, warmed E2E share, and `16/16` upstream parity are measured directly on the shipped
> fixed vendored `MossAudio4BCaptioner` below.

| System (`#3` cache) | Qwen3-VL Clotho MRR | Δ vs `paraspeechclap` [95% CI] | OmniEVIE MRR | Dense Attr Primary (Δ vs CLAP) |
|---|---:|---:|---:|---:|
| `qwen3-omni-captioner` | **0.273** | +0.246 [+0.207, +0.286] | 0.301 | 0.592 (−0.041) |
| `paraspeechclap+qwen3-omni-captioner` | **0.271** | +0.244 [+0.206, +0.285] | 0.287 | 0.600 (−0.033) |
| `paraspeechclap+moss-8b` | **0.199** | +0.173 [+0.137, +0.210] | 0.196 | 0.617 (−0.015) |
| `moss-8b` | **0.190** | +0.164 [+0.128, +0.201] | 0.200 | 0.600 (−0.033) |
| `paraspeechclap+moss-4b` | **0.155** | +0.129 [+0.097, +0.162] | 0.155 | 0.622 (−0.010) |
| `moss-4b` | **0.151** | +0.125 [+0.093, +0.159] | 0.170 | 0.609 (−0.024) |
| `paraspeechclap` | **0.026** | — | 0.027 | 0.633 (—) |
| `deterministic` | **0.020** | −0.006 [−0.019, +0.007] | 0.021 | 0.359 (−0.274) |

- **Selection-set retrieval & combination dilution (`#3` cache):** `paraspeechclap+moss-4b` clears
  the `+0.10` MRR bar on both `Qwen/Qwen3-VL-Embedding-2B` (`+0.129 [+0.097, +0.162]`, R@10
  `0.330` vs `0.030`) and `OmniEVIE-4B` (`+0.128 [+0.098, +0.160]`, exact `0.000000` parity on
  all five `#3` references). Adding ParaSpeechCLAP voice tags causes no Clotho MRR dilution on
  Qwen3-VL (`+0.004 [−0.009, +0.017]` vs `moss-4b` alone; `−0.014` on OmniEVIE).
- **Shipped fixed-model held-out Clotho (118 untouched clips, `Qwen3-VL-Embedding-2B`):**
  `paraspeechclap+moss-4b` scores **0.269 MRR** (`R@10 0.500`, `All-5 MRR 0.277`) vs `0.079`
  for `paraspeechclap` (`+0.190 [+0.119, +0.262]`; zero dilution `+0.005 [−0.030, +0.038]` vs
  `moss-4b`'s `0.264`; `0` empty captions, `1/118` token-cap hit on `clotho:5336`).
- **Shipped fixed-model voice-attribute preservation (all 432 CREMA-D + RAVDESS clips, dense
  `Qwen3-VL-Embedding-2B`):** `paraspeechclap+moss-4b-fixed` scores **`0.619`** vs `0.633` for
  `paraspeechclap` (`−0.014 [−0.036, +0.008]` clip-level, `[−0.035, +0.007]` actor-clustered —
  passes the `>= −0.02` (drop `<= 0.02`) bar; `0` empty captions, `0` token-cap hits, `432/432`
  verbatim voice prefix, and `+0.015` above fixed `moss-4b-fixed` alone at `0.604`). Exact emotion
  prompts used in `evals/audio_sound_pass.py`: `anger` (`"A speaker with an angry tone."`), `disgust`
  (`"A speaker with a disgusted tone."`), `fear` (`"A speaker with a fearful or scared tone."`),
  `happy` (`"A speaker with a happy or joyful tone."`), `neutral` (`"A speaker with a neutral or
  matter-of-fact tone."`), `sad` (`"A speaker with a sad or saddened tone."`), `calm` (`"A speaker
  with a calm or relaxed tone."`), `surprise` (`"A speaker with a surprised tone."`).
- **VRAM, speed & warmed E2E share (RTX 5090, offline):** vendored `MossAudio4BCaptioner` peaks
  at `11,278 MiB` (`10,650 MiB` above the `628 MiB` CUDA context -> `MOSS_4B_PEAK_VRAM_MIB =
  12288`); the co-resident `ParaSpeechCLAP + MOSS-4B` pair peaks at **`14,064 MiB`** (`<= 16,384
  MiB`). Timed Clotho RTF median is **`0.0714`** (5 runs × 8 clips, range `0.0709`–`0.0753`,
  `94.4` tok/s, `85%` GPU util; `<= 0.25` bar). In a warmed 8-clip E2E breakdown (explicit
  untimed warmup on Whisper, ParaSpeechCLAP, MOSS-4B, and Qwen3-VL; `0` competing GPU compute
  samples; `94%` GPU util), `MOSS-4B` takes `10.785 s` (**`91.9%`** of `11.736 s` total; per-clip
  median **`92.7%`** at median `125` tokens/clip), superseding `verify-prod` Step D's initial
  single-clip `14.0%` figure which had an unwarmed Whisper first call (`2.97 s`) and a short
  46-token clip (`clotho:5597`). Keeping the full daemon co-resident (`Qwen3-VL-2B` +
  `Whisper small` + `ParaSpeechCLAP` + `MOSS-4B` + 2 GiB headroom) budgets `26,624 MiB` under
  `device=auto` (fits 32 GiB cards; falls back to CPU on 16–24 GiB cards).
- **Fidelity gate failure & `#3` cache root cause:** the pre-registered cache-cosine check
  (`fidelity_zero_errors_and_cosine`) failed (`median 0.7456`, `min 0.2611` on `clotho:5663`,
  where `#3` hallucinated a male speaker on a chiming tower bell while vendored `MOSS-4B`
  described a cast bronze bell tolling). A controlled check on RTX 5090 (`transformers 5.17.0`)
  confirmed upstream `MossAudioModel.from_pretrained(..., device_map="cuda:0")` left
  `SinusoidsPositionEmbedding.inv_timescales` at `absmax = 0.0` (matching `#3`'s cache **`4/4`**);
  restoring `inv_timescales` (`absmax = 1.0`) matched our vendored `MossAudio4BCaptioner`
  **`16/16`** (`100%` exact match). Because the sole pre-registered Rule 1 failure was caused by
  fixing that upstream `#3` cache defect and the shipped fixed model passes every retrieval,
  432-clip attribute, VRAM, RTF, and 118-clip held-out bar, `--audio-sound-captioner moss-4b`
  (`MEDIA_INDEX_AUDIO_SOUND_CAPTIONER`) is shipped as the opt-in CLI sound pass (`none` remains
  the default), with Rule 1's `FAIL` verdict preserved unmodified.
- **Rule 2 follow-up triggered (`#3` cache):** `paraspeechclap+qwen3-omni-captioner` beat
  `#3`-cached `paraspeechclap+moss-4b` by `+0.115 [+0.077, +0.155]` MRR on `Qwen3-VL-Embedding-2B`
  (at ~28.7 GiB in a separate vLLM venv), tracked in `poipoi300/media-index#39`; the upstream
  `#3` `audio_bakeoff.py` `inv_timescales` meta-buffer fix is tracked in `#40`.

## `media-index#15` OmniEVIE-4B Mixed-Size Page VRAM Budget (pre-registered 2026-12-16)

In `#2`, `OmniEVIE4BBackend` (`max_batch_size=8`, `max_batch_tokens=16384`, `peak_vram_mib=12288`)
peaked at `17.5 GiB` (`17,938 MiB`) indexing the 2,470 mixed-size ViDoRe V3 pages from
`public-bakeoff-v1`, above the `16 GiB` Spatial Renderer coexistence budget, even though
same-size `1700×2200` pages showed no measurable speedup from batching (`1.44 → 1.48` pages/s,
`p = 0.54`). `OmniEVIE4BBackend._image_batch_limit` now derives its visual batch token budget
from `peak_vram_mib` via `image_batch_token_budget` (`OMNIEVIE_BASE_VRAM_MIB = 9728`,
`OMNIEVIE_VISUAL_MIB_PER_TOKEN = 0.80`), capped by `max_batch_tokens`. At default
`peak_vram_mib = 12288` (`3,200` visual tokens), small photos (e.g. Flickr30k `≤ 256` tokens)
keep `bs = 8` and text keeps `max_batch_tokens = 16384`, while document pages (`2,728–4,096`
estimated tokens) run `bs = 1`; at `peak_vram_mib = 16384` (`8,320` tokens), pages scale up to
`bs = 2–3`.

[`omnievie_page_vram.py`](omnievie_page_vram.py) evaluates this offline against the cached
`public-bakeoff-v1` pages (read-only; original `public-bakeoff-v1` caches and reports untouched),
storing raw artifacts under `~/.cache/media-index/evals/runs/omnievie-page-vram-v1/<condition>/`:

```sh
P=~/.cache/media-index/venvs/gpu-eval/bin/python
HF_HUB_OFFLINE=1 $P -I evals/omnievie_page_vram.py run-pages --condition full-12g
HF_HUB_OFFLINE=1 $P -I evals/omnievie_page_vram.py run-pages --condition mixed-16g
HF_HUB_OFFLINE=1 $P -I evals/omnievie_page_vram.py run-pages --condition mixed-legacy-16k
HF_HUB_OFFLINE=1 $P -I evals/omnievie_page_vram.py run-abba --runs 6 --warmup 2
$P -I evals/omnievie_page_vram.py report --out evals/results/omnievie_page_vram_v1
```

**Conditions & decoupling:**

- **Clean-process VRAM runs** (separate processes, zero `torch.cuda.empty_cache()` calls during
  encoding, `chunk_size = 16`, `--gdn-kernel torch`, atomic checkpoints every 120 s, recording
  `torch.cuda.max_memory_allocated`, `torch.cuda.max_memory_reserved`, and background-polled
  `libnvidia-ml.so.1` per-process VRAM):
  1. `full-12g`: production default (`peak_vram_mib = 12288`) across all 2,470 mixed pages.
  2. `mixed-16g`: `peak_vram_mib = 16384` across 10 representative mixed-size chunks (160 pages
     covering 6 of 7 pixel dimensions and all 4 distinct ViT grid shapes — `1387×1970` shares
     `[1, 124, 86]` with `1386×1970`/`1386×1969` — exercising multi-page `bs = 2–3` batches).
  3. `mixed-legacy-16k`: uncapped baseline (`peak_vram_mib = 32768`, `max_batch_tokens = 16384`,
     `bs = 4–6`) on the same 160 mixed pages.
- **Decoupled ABBA throughput** (`abba-mixed`, no VRAM claims from this shared-model process):
  6 timed runs per side (3 balanced ABBA blocks after 2 warmups, exact permutation Mann-Whitney U
  at α = 0.05, `min_effect = 10%`) comparing `vram_budgeted` (`12288`) vs `legacy_16k` (`32768`)
  on 32 preloaded mixed-size pages (two 16-page chunks spanning `1700×2200`, `1654×2339`,
  `1386×1970`, and `1386×1969`), plus a 64-photo non-regression check confirming `bs = 8`.

**Acceptance criteria, fixed before running:**

1. `full-12g` encodes all 2,470 pages with `0` errors in a single unbroken run (`resumed_from == 0`).
2. `full-12g` peaks strictly `< 16,384 MiB` (`16 GiB`) and `<= 12,288 MiB` across all three VRAM
   metrics (`max_memory_allocated`, `max_memory_reserved`, and NVML process peak); `mixed-16g`
   exercises `bs >= 2` and peaks `< 16,384 MiB` across all three metrics.
3. Output parity against frozen `public-bakeoff-v1/omnievie-4b/reps-page.npz`: zero structural
   invariant errors (`int8`, `(K, 64)`, `1 <= K <= 128`, non-zero norms), reconstructed 64D mean
   cosine `mean >= 0.995` and `p01 >= 0.99`, with `min` and symmetric centroid self-MaxSim reported.
4. `abba-mixed` has `0` errors, no foreign compute GPU process during timed windows, and
   `vram_budgeted` executes `bs = 8` on the 64 Flickr30k photos.

### Result (2026-12-16)

Reports: [`results/omnievie_page_vram_v1.md`](results/omnievie_page_vram_v1.md),
[`results/omnievie_page_vram_v1.json`](results/omnievie_page_vram_v1.json). All 17 pre-registered
gate checks pass (`0` errors, `resumed_from = 0`; executed on pre-rebase commit `06ffe76`,
identical in OmniEVIE runtime code to the rebased commits).

| Condition | Pages | `peak_vram_mib` | Token budget | Max batch | Peak allocated | Peak reserved | Peak NVML process | Pages/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `full-12g` | 2,470 | 12,288 | 3,200 | 1 | **9.69 GiB** (9,920 MiB) | **10.53 GiB** (10,784 MiB) | **11.16 GiB** (11,432 MiB) | 1.404 |
| `mixed-16g` | 160 | 16,384 | 8,320 | 3 | 10.92 GiB (11,186 MiB) | 13.16 GiB (13,472 MiB) | 13.79 GiB (14,120 MiB) | 1.514 |
| `mixed-legacy-16k` | 160 | 32,768 | 16,384 | 6 | 13.28 GiB (13,595 MiB) | 18.20 GiB (18,636 MiB) | 18.83 GiB (19,284 MiB) | 1.516 |

- **Coexistence budget met with headroom.** Across all 2,470 mixed-size ViDoRe V3 pages in one
  unbroken run, production default `OmniEVIE4BBackend()` (`peak_vram_mib = 12288`) peaks at
  **9.69 GiB** allocated, **10.53 GiB** reserved, and **11.16 GiB** NVML process VRAM — `4.84 GiB`
  below the `16 GiB` Spatial Renderer coexistence budget and `0.84 GiB` below its own declared
  `12 GiB` backend budget. At `peak_vram_mib = 16384`, multi-page `bs = 2–3` batches stay at
  `13.79 GiB` NVML process VRAM.
- **Reconciling `#2` vs `mixed-legacy-16k`.** On the current codebase, uncapped `16,384`-token
  batching (`bs = 4` on `1700×2200` / `1654×2339`, `bs = 6` on `1386×1970`) peaks at `13.28 GiB`
  allocated (`torch.cuda.max_memory_allocated`), while PyTorch's caching allocator retains
  incompatible multi-GiB activation blocks across shape transitions, driving `18.20 GiB` reserved
  and `18.83 GiB` NVML process VRAM (well above `16 GiB`). The historical `#2` record of
  `17.5 GiB` (`17,938 MiB`) allocated in `bakeoff_public_v1.json` is preserved untouched.
- **No throughput regression & photo batching preserved.** In decoupled 6-run balanced ABBA on 32
  mixed-size pages (`0` competing GPU processes), `vram_budgeted` (`1.774` pages/s, range
  `1.662–1.785`) vs `legacy_16k` (`1.757` pages/s, range `1.715–1.771`) shows no measurable
  difference (`1.010×`, exact permutation `p = 0.2403`). Stage timing on `full-12g` (`65.0%` GPU
  forward `model._run`, `25.4%` serial CPU ST-HAC pooling, `4.0%` PIL decode, `5.6%` processor +
  host overhead; `64.5%` mean device GPU util, shared-host figure as concurrent sibling GPU jobs
  overlapped during the 29 min pass) shows each ~3,700-token page already saturates the forward
  kernels while CPU pooling runs per page. On 64 Flickr30k photos, `vram_budgeted` preserves
  identical `max_batch_size = 8` batching.
- **Vector parity.** All 2,470 pages pass structural invariants (`0` errors) and agree closely
  with the frozen `#2` page centroids (reconstructed 64D mean cosine mean `0.99885`, p01
  `0.99703`, min `0.99435`; symmetric centroid self-MaxSim mean `0.98459`).
- **Effect on `#10` backend decision:** prerequisite #2 (`#15`, peak indexing VRAM under `16 GiB`)
  is now met; production default remains `Qwen/Qwen3-VL-Embedding-2B` until `#10` prerequisites
  #1 (per-kind score calibration) and #3 (GPU yield leases and hybrid storage keys) are met.

## `media-index#35` Held-Out GPU ASR Default Evaluation (pre-registered 2026-12-16)

In `#17`, `faster-whisper` `large-v3-turbo` (CUDA `float16`, production decode) reached 2.10% WER
with 0 loops in 3 seeds on the 200 LibriSpeech `test-clean` utterances of `#3` (vs `small` at
3.15% CUDA `float16` / 3.40% CPU `int8`), peaking at 2720 MiB vs `small`'s 1312 MiB. Because
those 200 read-speech utterances were the selection set, [`asr_heldout.py`](asr_heldout.py)
evaluates `large-v3-turbo` against `small` on held-out public audio never used in `#3` or `#17`,
using disjoint cache (`~/.cache/media-index/evals/asr-heldout-v1/`) and run storage
(`~/.cache/media-index/evals/runs/asr-heldout-v1/`).

```sh
# gpu-eval venv; serialize GPU access; keep CPU thread caps <= 4
P=~/.cache/media-index/venvs/gpu-eval/bin/python
$P -I evals/asr_heldout.py build
HF_HUB_OFFLINE=1 $P -I evals/asr_heldout.py run-all
HF_HUB_OFFLINE=1 $P -I evals/asr_heldout.py vram-check
HF_HUB_OFFLINE=1 $P -I evals/asr_heldout.py abba-rtf
HF_HUB_OFFLINE=1 $P -I evals/asr_heldout.py cpu-sanity
$P -I evals/asr_heldout.py report --out evals/results/asr_heldout_v1
```

**Systems under test (production decode preserved):**

- Incumbent: `small` (`Systran/faster-whisper-small`, CUDA `float16`).
- Challenger: `large-v3-turbo` (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, MIT CTranslate2
  conversion of `openai/whisper-large-v3-turbo` mapped by `faster-whisper 1.2.1`, CUDA `float16`).
- Both run through unmodified `FasterWhisperAsrBackend.transcribe(samples_16k, device="gpu")`
  (`word_timestamps=True`, `vad_filter=True`, `condition_on_previous_text=True`,
  `hallucination_silence_threshold=None`, default temperature fallback schedule). A non-mutating
  `DecodeProbe` asserts production kwargs are unchanged and records per-segment `temperature`,
  `compression_ratio`, `avg_logprob`, `info.duration`, and `info.duration_after_vad` (documenting
  production Silero VAD silence compression without altering production settings).
- Audio is cached in its native parquet byte format (`.flac` / native Earnings-21 format, never
  re-encoded to `.wav`) and decoded with production `decode_audio_mono_16k` (PyAV in-process),
  with a 4-clip-per-stratum parity check against `librosa.load`.

**Held-out datasets (fixed before download, zero overlap with `#3`/`#17`, ~1.11 GiB total):**

1. **Stratum A — `librispeech-test-other` (harder/accented short-form read speech):**
   - Source: `openslr/librispeech_asr` `all/test.other/0000.parquet` (~333 MB), **CC BY 4.0**
     (Panayotov et al., ICASSP 2015, OpenSLR SLR12). Downloaded directly as raw parquet (no
     executable dataset scripts).
   - Disjointness: assert zero speaker-ID and zero utterance-ID overlap with
     `~/.cache/media-index/evals/audio-bakeoff-v1/dataset.json` (`test-clean`).
   - Deterministic sampling (`SEED = 20261216`): sort speakers ascending and utterances by `id`
     ascending; draw `600 // num_speakers` utterances per speaker (capped at availability), then
     assign remainder deterministically across speakers with remaining utterances (`rng.sample`),
     producing **600 utterances across all 33 speakers** (~1.1 h), frozen in shuffled manifest
     order.
2. **Stratum B1 — `earnings21-long-form` (real unsegmented multi-speaker long-form recordings):**
   - Source: `distil-whisper/earnings21` `full/test-00000-of-00002-898460a55d4a6c5a.parquet` and
     `full/test-00001-of-00002-86e85af4df8a40ca.parquet` (~773 MB total; mirror of Rev.ai
     `revdotcom/speech-datasets` Earnings-21), **CC BY-SA 4.0** (Del Rio et al., Interspeech
     2021). Raw parquet only; no Earnings-21 reference transcript text is committed to this MIT
     repository.
   - Deterministic sampling (`SEED = 20261216`): group the 44 full calls by `sector` (9 sectors,
     sorted alphabetically, calls sorted by `file_id`); draw 1 call per sector first (9 calls,
     no shortest-call bias), then draw 6 additional calls uniformly without replacement from the
     remaining 35 calls → **15 independent real full recordings** (~11–13 h audio). Each full
     recording is transcribed directly via `FasterWhisperAsrBackend.transcribe` to score exact
     full-call WER and stress-test multi-window decoding.
3. **Stratum B2 — Production 30 s overlapping windows + deterministic silence/noise probes:**
   - The first 4 calls of Stratum B1 (sorted by `file_id`) sliced with production
     `iter_audio_windows(window_sec=30.0, hop_sec=25.0)` (~400–550 real 30 s windows), PLUS 16
     deterministic 30 s non-speech/silence probe windows (pure silence, `-55 dBFS` / `-48 dBFS`
     pink-filtered noise, and low-level 60 Hz hum) so silence-hallucination detection is never
     vacuous.
   - Disclosure: `test-other` and `earnings21` are held out from `#3`/`#17` configuration
     selection, but cannot be guaranteed absent from Whisper v3's upstream weakly-supervised
     pretraining corpus.

**Normalization, seeding, alignment, and metrics:**

- **Primary normalizer:** `transformers.models.whisper.english_normalizer.EnglishTextNormalizer`
  loaded with the official `openai/whisper-large-v3-turbo` `normalizer.json` (1,740 entries, MIT,
  pinned SHA-256 `bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd`), with curly
  apostrophes (`\u2019`/`\u2018`) mapped to `'` before normalization so contractions expand
  identically. Assert `len(ref_words) > 0` and bracket-stripping removes `< 5%` of reference chars
  per item. Secondary diagnostic normalizers: `#3` `_normalize` and `#17` `normalize_quotes`.
- **Exact fast alignment:** exact word-level Levenshtein distance and `trailing_insertions` via
  Myers bit-vector DP in pure Python `int` (bit-for-bit identical to `audio_bakeoff.word_errors`
  and `asr_loops.trailing_insertions`), plus contiguous insertion-burst detection on aligned
  opcodes.
- **Seeds & checkpointing:** 3 fixed seeds `(0, 1, 2)` per model per stratum. Each
  `(model, stratum, seed)` runs in a fresh process with `ctranslate2.set_random_seed(seed)` before
  model load, writes per-item rows to `*.partial.jsonl` (flushed per item), atomically writes
  `*.meta.json.tmp` → `*.meta.json`, and atomically renames `*.partial.jsonl` → `*.jsonl`.
  Resume validates `run_problems` (completeness, zero errors, `dataset_sha256`, `model_snapshot`,
  `seed`) before skipping; interrupted runs restart cleanly to preserve exact CTranslate2 sampler
  state.
- **Loop, short-append, language & timestamp checks:**
  - Stratum A: exact `#17` `loop_reasons` (`repeat` 4-gram > ref, `runaway` ≥ max(5, ⌈25% ref⌉),
    `appended` ≥ 3 trailing words) and `short_appends` (1–2 trailing words) on Whisper-normalized
    words (plus `#17` quote-aware diagnostic).
  - Stratum B1 (long-form episodes): `local_repeat_4gram` (any 4-gram with max count in any
    50-word window of `hyp` > max(2, ref max 50-word window count)), `local_repeat_8gram` (any
    8-gram with max count in any 200-word window of `hyp` > max(1, ref max 200-word window
    count)), `insertion_burst` (contiguous unmatched insertion block ≥ 25 words), `runaway`
    (`len(hyp) - len(ref) >= max(20, ceil(0.15 * len(ref)))`), and `appended`
    (`trailing_insertions >= 5`). Also report exact `#17` `loop_reasons`, `short_appends`,
    `language != "en"`, and sampled-segment counts as diagnostics.
  - Stratum B2 (production 30 s windows + 16 silence probes): per-window `repeat` (4-gram ≥ 3×
    or 6-gram ≥ 2×), `runaway_wpm` (`words >= 15` and `wpm > 350`), `silence_hallucination`
    (≥ 3 words on silence probes or windows with `speech_ratio < 0.05` and `rms_dbfs <= -45`),
    `language != "en"`, speech-active empty transcripts (`speech_ratio >= 0.30`, `rms_dbfs > -35`,
    `words == 0`), and `compute_deterministic_features` finiteness.
  - Word timestamps: every word checks `math.isfinite`, `0 <= start_sec <= end_sec <= duration + 0.5`,
    and monotonic `start_sec`.
- **Uncertainty:** 10,000-resample paired bootstrap 95% CIs (`SEED = 20261216`) on
  `ΔWER = WER_turbo - WER_small`: speaker-clustered (resampling 33 whole speakers) on Stratum A
  (utterance-level secondary); recording-level (resampling 15 recordings, both corpus-weighted
  primary and equal-recording-weight macro diagnostic) on Stratum B1.

**VRAM budget calibration (single pre-registered formula):**

- In a fresh process after PyTorch initializes CUDA (`torch_ctx_mib`), load
  `FasterWhisperAsrBackend("large-v3-turbo")` and run production-shaped inputs (Stratum A short
  utterances + Stratum B2 30 s windows) while polling `nvidia-smi` every 50 ms to measure
  `delta_above_torch_ctx_mib = peak_process_vram_mib - torch_ctx_mib` (capturing CTranslate2's
  CUDA 12 `libcublas.so.12` overhead without double-counting PyTorch's CUDA context, matching
  `CLAP_PEAK_VRAM_MIB` and `MOSS_4B_PEAK_VRAM_MIB`).
- Set `WHISPER_PEAK_VRAM_MIB["large-v3-turbo"] = ceil_256(delta_above_torch_ctx_mib * 1.15)`
  (`math.ceil(x / 256) * 256`; also aliased for `"turbo"`).
- Realistic live 3-model co-resident peak check: in one process, load and exercise
  `Qwen/Qwen3-VL-Embedding-2B` (batch-8 texts/images), `ParaSpeechClapCaptioner.caption_batch`
  (8 × 30 s windows), and `FasterWhisperAsrBackend("large-v3-turbo")` (30 s windows), measure
  process peak VRAM, and verify `asr.unload_gpu()` reclaims VRAM. Standalone raw peaks on A, B1,
  and B2 are reported alongside as diagnostics.

**ABBA RTF benchmark (`benchmark-checklist`):**

- Deterministic timed slice: first 100 utterances of Stratum A (sorted by `id`) + the shortest
  call of Stratum B2 sliced into production 30 s / 25 s-hop windows, pre-decoded into float32 RAM
  before timing.
- 6 timed runs per side (12 runs total) in strict ABBA order (`S, T, T, S, S, T, T, S, S, T, T, S`),
  each in a fresh subprocess with `ctranslate2.set_random_seed(0)`, warming up 1 short utterance +
  1 full 30 s window (discarded) without initializing a PyTorch CUDA context. Assert `errors == 0`,
  `len(results) == n`, `total_words > 0`.
- Poll competing non-GUI GPU compute processes (`> 0 MiB` foreign compute = contaminated), host
  load, and kernel Xid faults (`dmesg`/`journalctl -k -b`; report `unavailable` if restricted,
  never `0`). A contaminated session is discarded and re-run as a complete 12-run ABBA block.
- Speed-difference claims use two-sided `scipy.stats.mannwhitneyu(..., method=PermutationMethod())`
  at `α = 0.05` with smallest worthwhile effect `>= 10%` relative median RTF difference. A
  separate unreported profile (`cProfile` + 3-point VAD/timestamp ablation + `nvidia-smi dmon` +
  RTX 5090 bandwidth ceiling arithmetic) names the limiter, and a warmed E2E breakdown
  (`decode + ASR + deterministic features + ParaSpeechCLAP + Qwen3-VL-Embedding-2B`) measures
  ASR's share for both models.
- Un-gated CPU `int8` sanity check (15 Stratum A utterances, 4 CPU threads): measure RTF, RSS,
  and load time for `small` vs `large-v3-turbo` to inform `--cpu-only` default behavior.

**Pre-registered decision rules (fixed before any held-out data is downloaded or evaluated):**

Switch the GPU ASR default to `large-v3-turbo` **if and only if ALL FIVE GATES PASS**:

1. **Completeness & integrity:** 0 exceptions across all 3 seeds on A, B1, and B2; 0 overlap with
   `#3`/`#17`; `normalizer.json` SHA-256 verified; bracket-stripping `< 5%` per item.
2. **Quality (Whisper English-normalized WER):**
   - Stratum A (`test-other`, 600 utts / 33 speakers): 3-seed mean `ΔWER <= -0.0050` (≥ 0.50 pp
     improvement), speaker-clustered 95% paired bootstrap `ci_high < 0`, and every individual
     `turbo` seed beats `small`'s 3-seed mean WER.
   - Stratum B1 (`earnings21`, 15 calls): 3-seed mean corpus `ΔWER <= -0.0050` (≥ 0.50 pp
     improvement), recording-level 95% paired bootstrap `ci_high < 0`, every individual `turbo`
     seed beats `small`'s 3-seed mean WER, and no recording's 3-seed mean regresses by `> +2.0 pp`.
3. **Reliability, loops & timestamps (all 3 seeds):**
   - Word timestamps: 100% finite, monotonic, and in range on production-length Strata A and B2;
     on non-production full-recording B1, `turbo` violation word rate `<= small` and `< 0.01%`.
   - Stratum A: `turbo` 3-seed mean `#17` loop count `<= max(small_mean, 1/3)` and `<= 1%` of
     utterances in every seed; `short_appends` mean rate `<= max(small_mean_rate + 0.01, 0.02)`.
   - Stratum B1: `turbo` 3-seed mean total long-form loop episodes `<= small` mean total episodes
     (or `<= 1` non-runaway episode per seed if `small == 0`).
   - Stratum B2: `turbo` 3-seed mean loop-window count `<= max(small_mean, 0.005 * windows)` and
     silence-probe hallucination count `<= max(small_mean, 1)`.
4. **VRAM budget (16 GiB coexistence):**
   - Calibrated `WHISPER_PEAK_VRAM_MIB["large-v3-turbo"] <= 3,584 MiB` (`7168 + 3584 + turbo +
     2048 <= 16,384 MiB`) **AND** live realistic 3-model co-resident peak `<= 14,336 MiB`, with
     verified VRAM reclamation on `asr.unload_gpu()`.
5. **Throughput (ABBA RTF):**
   - Clean 12-run ABBA block: `turbo` median RTF `<= 0.10` AND `<= 2.0 * small_median_rtf`, with
     named limiter and warmed E2E share.

If all 5 gates pass: switch `DEFAULT_ASR_MODEL = "large-v3-turbo"` (binding
`FasterWhisperAsrBackend.__init__` to `DEFAULT_ASR_MODEL`) if the CPU `int8` sanity check has
`RTF <= 0.75` and `RSS <= 4 GiB`; otherwise keep `"small"` as the `--cpu-only` default while
switching GPU-enabled daemons to `"large-v3-turbo"` (explicitly reflected in
`audio_pipeline_signature`). If **any** gate fails or is inconclusive, keep
`DEFAULT_ASR_MODEL = "small"` and record why in `evals/results/asr_heldout_v1.md`.

**Implementation notes after registration**

The comparison, samples, seeds, production decode, and numerical decision thresholds
are from the pre-registration in `44a820e`. Use the host's shared GPU lock with
`flock --close` for the GPU commands above. Completed runs are reusable only if the
manifest, model snapshot, and decoder versions match. For a different condition, set
`MEDIA_INDEX_ASR_HELDOUT_RUNS` to a fresh directory. To provision a fresh manifest
without replacing the original inputs, also set `MEDIA_INDEX_ASR_HELDOUT_DATA`.
An interrupted seed restarts
with its registered random seed and retains the previous partial JSONL. A full-call
restart replays that seed because CTranslate2 does not expose sampler state.

The source files used for the December run came from LibriSpeech revision
`71cacbfb7e2354c4226d01e70d77d5fca3d04ba1` and Earnings-21 revision
`5956ebd0b2ba89bbff20e6a001415b23b27fd4cb`. The builder pins those revisions for
future provisioning.

The scorer pairs B1 timestamps by seed. A B1 episode joins overlapping repeat,
insertion, and suffix spans. Repetition spans come from above-reference local windows.
Insertion bursts use a minimum-edit alignment with the longest optimal suffix followed
by match/substitution, deletion, and insertion precedence. The `#17` diagnostic uses
the same trailing count as before.

The December 2026 inference files share a clean source revision and record decoder
versions, model snapshots, and the manifest SHA-256. The original manifest does not
bind individual audio bytes and the run metadata does not bind the production
decoder source bytes. The report preserves the measurements but does not certify
the original files against the stricter completeness gate. New runs bind both.

The December 2026 run's raw ABBA data records process identities at the start and end of
each timed pass and samples aggregate foreign VRAM within each pass. It bounds the relative
RTF on this block, but cannot establish a clean block throughout. The profile measures
VAD and timestamp effects without resolving a GPU-side resource bottleneck. The
co-resident unload sample followed an ASR unload and a PyTorch cache flush. The observed
peak still applies, and only the standalone measurement isolates ASR reclamation. The
report generator preserves these limitations. Future ABBA runs sample process identities
throughout each pass, and future co-resident checks sample after the ASR unload before
flushing PyTorch's cache.

### Result (2026-12-17)

Keep `small`. Turbo lowered Whisper-normalized WER on both held-out sets, and the
co-resident process peak exceeded the registered memory cap.
[Full evaluation report](results/asr_heldout_v1.md)

All 18 quality runs completed from `d00ac84` on the same dataset manifest. A
post-run SHA-256 check matched all 615 cached recordings and reference strings to
the pinned source files. All 16 synthetic probes matched deterministic
regeneration byte for byte.

## `media-index#65` OmniEVIE-4B Ward Pooling Overlapped with GPU Encoding

OmniEVIE-4B pools each image's visual tokens with ST-HAC Ward clustering (sklearn, about
0.15-0.2 s on 4,096 tokens) on the CPU. Before #65 that pooling, and the decode of raw bytes,
ran on the thread that drives the GPU, so the GPU sat idle during them. Now each batch's
pooling runs on worker threads while the GPU encodes the next batch, and bytes decode in
parallel before the first forward (`OmniEVIE4BBackend(pool_workers=4)`; `0` keeps the serial
path). [`omnievie_ward_overlap.py`](omnievie_ward_overlap.py) times
`encode_image_bytes_with_records`, the call the indexer's GPU consumer makes per window, with
both settings on one loaded model. Each side gets 2 warm-ups and 7 timed ABBA runs. The
script compares every run's records byte for byte with the first serial run, and adds a stage
breakdown whose forward-only rate is the GPU-bound ceiling.

### Result (2026-12-17)

On 24 private photos, throughput went from **1.44 to 1.90 images/s**, a 1.32x median
speedup (`p = 0.0006`, ranges disjoint). That moves it from 57% to 75% of the forward-only
ceiling. The records matched the serial run byte for byte in every run. Preprocessing under
the model lock is now the largest serial stage beside the forward pass (`media-index#77`). Details, the load
average (57-134 on 32 cores) and the limiter are in
[`results/omnievie_ward_overlap_v1.md`](results/omnievie_ward_overlap_v1.md).

## `media-index#66` OmniEVIE-4B Image-Token Cap, 1,024 vs 4,096 (pre-registered 2026-12-17)

[`omnievie_token_cap.py`](omnievie_token_cap.py) compares `OmniEVIE4BBackend(max_image_tokens=...)` at 1,024 tokens (the checkpoint's own processor cap) and 4,096 (the `omnievie 1.0.0` override and current default). The cap only touches still images. Its docstring lists every step's command. Private paths, folder names, axis texts and pictures stay in `--out`; `report` publishes aggregates only.

**Protocol.** It was fixed before any 1,024 result existed, then revised once after a two-seat review, still before any result.
- **P1:** ViDoRe V3 computer-science and HR page nDCG@10.
  - Covers all 533 English queries with a relevant page, ranked within the 2,470 pages by OmniEVIE's gated MaxSim.
  - All pages are re-encoded at both caps through `run_bakeoff.py` (`omnievie-4b` and `omnievie-4b-tok1024`).
  - Paired bootstrap over queries. Margin 0.02.
- **P2:** creator-folder precision@10 of `mu_avg` neighbours on the private Netpad catalog (8,665 images).
  - Bootstrap clustered by leaf directory. Margin 0.01.
- **Cost:** end-to-end encode time on pre-decoded images.
  - Covers processor resize, forward, Ward ST-HAC and packing.
  - 6 ABBA passes per side on 64 catalog images and 24 pages.
  - Mann–Whitney permutation test at α = 0.05; smallest effect 20%.
- **Decision rule:**
  - switch to 1,024 if it is non-inferior on both primaries and clearly cheaper, or if a primary favours it and it is non-inferior;
  - keep 4,096 if a primary favours 4,096 and 4,096 is non-inferior;
  - otherwise post the options on the issue and keep the default.

  A primary favours a cap when its CI excludes 0 in that cap's direction.
- **A gap in the rule:** the pre-registered text did not cover a switch branch and a keep branch both holding, which is what happened. It was settled after the results, as "no single winner": post the options. That follows the coordinating instruction to change the default only when the evidence is one-sided. `report` applies the rule mechanically (`decide`).
- **Descriptive only:** neighbour change against a rerun noise floor; MaxSim neighbours; overlap with Qwen3-VL; blind-judged top-20 picks on 10 text axes; the 100-query `public-bakeoff-v1` mixed corpus. Page-box localization (`#11`) is excluded.

**Result:** [`results/omnievie_token_cap_v1.md`](results/omnievie_token_cap_v1.md). Neither cap wins outright.
- 1,024 encodes high-resolution photos 3.8× faster and pages 5.5× faster.
- It ties on catalog neighbours and text axes.
- It is 0.010 nDCG@10 worse on pages: measurable, but inside the 0.02 margin.

Two branches of the rule hold, so the default stays at 4,096 until the user chooses on `#66`.

## `media-index#77` OmniEVIE-4B Preprocessing and Decode Beside GPU Encoding

After #65 the thread driving the GPU still preprocessed each batch under the model lock, and
every image of a window decoded before the first forward pass. Now the processor has its own
lock, and one thread preprocesses batch N+1 while the GPU runs batch N. A batch goes out once
its images are decoded and it is full, so each batch keeps the images it held before.
[`omnievie_preprocess_overlap.py`](omnievie_preprocess_overlap.py) times
`encode_image_bytes_with_records` on the #65 set in two forms on one loaded model. The `before`
side is the #65 path at `1a56bec` (exact-size groups), loaded from git. In ABBA blocks, each
block ends with a forward-only ceiling pass under that block's load. The script compares every
record byte for byte with the #65 serial path.

### Result (2026-12-18)

On the 24 private photos of #65, throughput went from **1.85 to 2.26 images/s**, a 1.22x
median speedup (`p = 0.00009`, labels permuted within blocks). The median run reached **90%**
of its block's forward-only ceiling, up from 73%. Records matched the serial path byte for
byte in all 31 runs. What remains is mostly the forward passes slowing beside the CPU
threads through the GIL; `media-index#83` below moves that work into processes. Details, the
load (76-168 on 32 cores) and the probes behind that limiter are in
[`results/omnievie_preprocess_overlap_v1.md`](results/omnievie_preprocess_overlap_v1.md).

## `media-index#83` OmniEVIE-4B Decode, Preprocessing and Pooling in Worker Processes

After #77 the forward passes still ran about 10% slower beside the decode, preprocessing and
Ward pooling threads, which share Python's GIL with the thread driving the GPU. Now 4 worker
processes do that work. Each one decodes a raw image staged in `/dev/shm` and preprocesses it
alone, which equals the whole-batch processor byte for byte. Each also pools tokens with one
torch thread. [`omnievie_preprocess_overlap.py`](omnievie_preprocess_overlap.py) runs the same
ABBA design as #77, with #77's path at `ac57fd6` as `before`.

### Result (2026-12-18)

The final run went from **2.19 to 2.32 images/s** (`p = 0.072` alone). Across three runs,
`after` beat `before` in 17 of 18 blocks. The time per call fell 6–9%, which is below the
protocol's 10% bar for calling a side faster. The final run's median reached **92.8%** of its
block's forward-only ceiling, against 86.9% before. Forward inflation fell from 1.11–1.13 to
1.01–1.02, so the GIL no longer limits the forward passes. The about-95% bar is not met
reliably: the three runs reached 93.6%, 95.4% (with foreign VRAM, so it does not count) and
92.8%. What remains is GPU idle time on the first image, the workers' hand-offs and the last
batch's pooling, 0.33–0.52 s per call, plus a residual forward slowdown of about 2%. Records
matched the serial path in all 93 runs.

The workers cost 3.6 GiB of RAM and 3.5–5.6 s on the first window after each model load. That
startup pays for itself after about 100–220 images. The load, the limiter analysis and the
options for the rest are in
[`results/omnievie_preprocess_overlap_v2.md`](results/omnievie_preprocess_overlap_v2.md).

## `media-index#84` OmniEVIE-4B Video Segments Beside the GPU

The indexer encoded each video segment in its own call. Preprocessing, the forward pass and
ST-HAC Ward pooling then ran one after another on one thread. Now a video's segments go to the
backend up to 8 per call. One thread preprocesses the next segment during each forward pass,
and 4 threads pool each segment during the next ones.
[`omnievie_video_overlap.py`](omnievie_video_overlap.py) times main's per-segment path at
`3c9ff91` against this path. It uses six public MomentBench videos with 572–3,000 video tokens
per segment, in 8 ABBA blocks with forward-only ceilings, and compares every record byte for
byte.

### Result (2026-12-18)

Encoding the six videos went from a median **10.14 to 8.01 s** (21% faster, `p = 1.0e-5`).
`after` reached 88% of the forward-only ceiling, against 70% for `before`. The records matched
main's in every run. The forward passes ran about 5% slower beside the threads, which is above
the preregistered 1.05 limit, so moving video pooling to the worker processes is a follow-up
(#94). Two earlier runs gave similar gains (22–25%) but saw foreign VRAM. Repeating the run was not in
the preregistration, and the record says so. See
[`results/omnievie_video_overlap_v1.md`](results/omnievie_video_overlap_v1.md).

## Extending for `media-index#2` (Full 4-Modality Bakeoff)

`#2` plugs multi-vector and 4-modality encoders (`tencent/OmniEVIE-4B` in 64D
`mu_avg`, 2048D mean-pool, and MUVERA FDE modes; `tencent/WeMM-Embedding-4B`;
`Ovis-Omni-Embedding-3B`) into `CandidateSpec` / `evaluate_split_quality` /
`benchmark_candidate_hardware` alongside screenshots, PDFs, audio, and video
queries, reusing the exact `viewer/docs/pca.md` deterministic float64 3D PCA
projection and RTX 5090 VRAM/latency protocol established here.
