# OmniEVIE batch parity and Torch/FLA cosine baselines (`media-index#67`)

[Issue #67](https://github.com/poipoi300/media-index/issues/67) asked two things. Why
couldn't the legacy replay in
[the Blackwell GDN trial](omnievie_gdn_blackwell_v1.md#legacy-triton-36-control)
reproduce the historical cosines of 0.992 for FLA and 0.9996 for Torch? And what would
baselines look like if they named their inputs and reduction?

## Cause

**Nothing drifted.** The historical figures and the replay's figures measure different
things, and both still reproduce exactly on the same environments and checkpoint.

- **The historical probe.** The figures came from a probe run on 2026-12-04 at 16:56.
  It is recorded only in that agent session's transcript, as `pad_dbg.py`. The probe
  encoded one 29-token sentence alone through the official `omnievie` API. It then
  repeated the sentence in one unpadded batch and reported each row's **minimum
  per-token cosine**.
  - The original script was rerun unchanged on the untouched Dec 4 venv with the
    source of 0df25b4. FLA gave 0.99234 for 4 rows and 0.99868 for 2 rows, in two runs.
    Torch gave 0.99958 and 0.99957, in one run; a second Torch run timed out waiting for
    the GPU lock. The image values were -0.0417 for FLA and -0.0312 for Torch. All of
    these equal the transcript's outputs to its five printed digits.
  - The runs below give the same text and image probe values on the #45 legacy venv.
    Torch gives the same text values on the modern stack too.
- **The #45 replay.** It reduced 38,258 tokens from 40 public items of mixed length to
  one minimum, with right padding, at batch caps 1 and 8. The runs below repeat that
  replay in the same process as the probe and reproduce the #45 table to within 1e-7.
  For example, the Torch page minimum is -0.201345 and the text minimum is 0.513542.
  The residual comes from float64 rather than float32 reductions. A minimum keeps
  falling as it covers more tokens and longer sequences, so the two protocols cannot
  agree.
- **No input or checkpoint change.**
  - The replay ran at c2ea89e, before #55's format restriction (f19d855) and #56's EXIF
    transpose (9281406).
  - A singleton-vs-batch comparison feeds the same decoded inputs to both sides.
  - Every run below hashed the processor outputs (`input_ids` and `pixel_values`) of
    every forward at both caps, and `summarize` requires all runs to match.
  - The model is the single cached snapshot `5a23e3f`. Its weights have not changed
    since Dec 4, before the probe.
- **No nondeterminism on the stacks the figures came from.** Legacy Torch, legacy FLA
  and modern Torch gave bit-identical outputs across separate processes. That held for
  three legacy FLA runs even though each autotuned from an empty cache and picked
  different winners. Modern FLA is the exception; see
  [Modern FLA autotuning](#modern-fla-autotuning).
- **The visual tail is old and common to every arm.**
  - The Dec 4 transcript already showed a minimum token cosine of -0.03 to -0.04 when
    one random 640 × 448 image was repeated three times in a batch, in both arms. Today
    it ranges from -0.031 to -0.043 across all arms and stacks.
  - The official and backend singleton paths agree exactly (cosine 1.0), so the
    reference is not at fault.
  - Between caps 1 and 8, 27.5–27.9% of page tokens fall below cosine 0.99 and
    9.9–10.1% below 0.9, in every arm. For photos the shares are 8.3–8.5% and 2.3–2.5%.
  - The FP32 GPU test holds same-geometry images above 0.9999. That test also switches
    attention to SDPA, so it does not separate BF16 precision from the attention
    implementation as the cause.

## Ladder from the probe to indexing

Each value is the minimum per-token cosine of one batch row against the same text
encoded alone. The reference is the backend at cap 1, which matches the official
singleton exactly. The probe sentence is always the first row.

- **Same-length rows** are prefixes of public texts cut to the probe's 29 tokens, so
  nothing pads.
- **Longer rows** are the first three public texts longer than the probe, so the probe
  row is right-padded.

The modern FLA columns are the three [autotune classes](#modern-fla-autotuning).

| Batch | Torch (both stacks) | Legacy FLA | Modern FLA A | Modern FLA B | Modern FLA C |
| --- | --- | --- | --- | --- | --- |
| Probe × 4 (historical) | 0.99958 | 0.99234 | 0.99187 | 0.99187 | 0.98778 |
| Probe × 2 (historical) | 0.99957 | 0.99868 | 0.99898 | 0.99898 | 0.99564 |
| Probe + 3 same-length | 0.99958, 0.9849, 0.9978, 0.9933 | 0.99234, 0.9978, 0.9814, 0.9949 | 0.99187, 0.9812, 0.9981, 0.9995 | as A | 0.98778, 0.9842, 0.9925, 0.9993 |
| Probe + 3 longer | 0.9982, 0.8970, 0.5905, 0.9814 | 0.9993, 0.6023, 0.6566, 0.9709 | 0.9992, 0.7778, 0.6894, 0.9930 | 0.9992, 0.5855, 0.7422, 0.9976 | 0.9979, 0.5842, 0.4871, 0.9865 |

The probe row barely moves when its neighbours change. The low values come from the
longer rows, whose minima each cover hundreds of tokens.

## Baselines on the 40 public inputs

Each arm encoded the same public bakeoff inputs: the first 8 pages of the most common
geometry, 16 photos and 16 texts. The dataset has SHA-256 `46b71b1f…3b33`, and the JSON
holds the item and forward hashes. Encoding used batch caps 1 and 8,
`max_image_tokens=4096` and a 16 GiB budget. The same caps produced the same forward
shapes in every arm.

- **Token columns** compare cap 1 with cap 8 in the #45 replay form. Whole texts go
  through `text_token_vectors`, and visual tokens through `_image_token_batches`.
  They report the mean, the 1st percentile and the minimum over all pooled tokens, then
  the median over items of each item's minimum.
- **Mean-vector columns** use the ABBA reduction: the minimum over items of the cosine
  between production `mean_f32` vectors. Each such minimum covers 8 pages, 16 photos or
  16 texts from one run, so differences near 1e-4 are within noise.

### Each arm's own batch effect (cap 1 vs cap 8)

| Workload | Arm | Token mean / p01 / min | Median item min | Min mean-vector cosine |
| --- | --- | --- | ---: | ---: |
| Page (29,256 tokens) | Legacy Torch | 0.955131 / 0.220678 / -0.201345 | -0.078 | 0.996987 |
| | Modern Torch | 0.955420 / 0.227363 / -0.211297 | -0.071 | 0.997411 |
| | Legacy FLA | 0.955147 / 0.212500 / -0.202922 | -0.073 | 0.996531 |
| | Modern FLA A / B / C | 0.954938 / 0.955334 / 0.955069 (mean) | -0.066 / -0.075 / -0.086 | 0.996317 / 0.998377 / 0.998027 |
| Photo (2,880 tokens) | Legacy Torch | 0.985872 / 0.416255 / -0.008972 | 0.340 | 0.995534 |
| | Modern Torch | 0.986300 / 0.450906 / -0.021673 | 0.353 | 0.995872 |
| | Legacy FLA | 0.986272 / 0.488507 / -0.001870 | 0.361 | 0.996039 |
| | Modern FLA A / B / C | 0.986204 / 0.985444 / 0.986079 (mean) | 0.334 / 0.280 / 0.391 | 0.996646 / 0.996649 / 0.996878 |
| Text (6,122 tokens) | Legacy and modern Torch | 0.998897 / 0.986255 / 0.513542 | 0.925 | 0.999140 |
| | Legacy FLA | 0.998219 / 0.985679 / 0.352385 | 0.715 | 0.999165 |
| | Modern FLA A / B / C | 0.998336 / 0.998108 / 0.998186 (mean) | 0.781 / 0.793 / 0.748 | 0.999281 / 0.998803 / 0.999093 |

The legacy rows equal the #45 table to within 1e-7. Two cells sit on a rounding
boundary and print one digit apart: the legacy FLA page mean is 0.95514748, and the
legacy Torch photo p01 is 0.41625548. Modern FLA's autotune keys include
the batch size, so its cap 1 and cap 8 can run differently tuned kernels. Its rows
therefore mix the batch effect with a config effect.

### Agreement between arms at the same batch cap

Each cell gives the minimum mean-vector cosine at cap 1, then at cap 8.

| Comparison | Page | Photo | Text |
| --- | --- | --- | --- |
| Same arm and stack, separate processes (all Torch, legacy FLA, FLA within a class) | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| Legacy vs modern Torch (stack upgrade) | 0.996157 / 0.998680 | 0.999681 / 0.999481 | 1.0 / 1.0 |
| Modern FLA A vs B | 0.998155 / 0.997648 | 0.999604 / 0.999548 | 0.999266 / 0.999286 |
| Modern FLA A vs C | 0.998979 / 0.998493 | 0.999540 / 0.999634 | 0.999168 / 0.999188 |
| Modern FLA B vs C | 0.999000 / 0.998502 | 0.999523 / 0.999441 | 0.998923 / 0.998809 |
| Legacy FLA vs legacy Torch | 0.997096 / 0.998092 | 0.999593 / 0.999376 | 0.998548 / 0.998561 |
| Modern FLA A vs modern Torch | 0.996864 / 0.998669 | 0.999714 / 0.999426 | 0.998834 / 0.998853 |
| Modern FLA B vs modern Torch | 0.998786 / 0.997688 | 0.999577 / 0.999306 | 0.998867 / 0.998976 |
| Modern FLA C vs modern Torch | 0.998259 / 0.998695 | 0.999628 / 0.999457 | 0.999182 / 0.998988 |

Class B against Torch at cap 8 gives 0.997688, 0.999306 and 0.998976. These equal the
ABBA trial's minimum cosines to every recorded digit, which is consistent with all of
the trial's FLA legs reusing one class B host cache.

## Modern FLA autotuning

On the modern stack, FLA's output depends on which kernel configs Triton's autotuner
picks. FLA stores the winners in the Triton cache (`FLA_CACHE_RESULTS=1` by default).
Every run records its winners and whether it used a private, empty cache (`fresh`).
Later runs also record how many winners the cache held at the start.

- **Shared cache.** Runs `modern-fla-shared-1` and `-2` shared one cache. The second
  reused the first's winners, and the two were bit-identical.
- **Empty caches.** Four independent autotunes (`a`, `b`, `c` and `shared-1`) gave
  three output classes: A = {a, c}, B = {b} and C = {shared-1, shared-2}. The shared
  cache was created during `shared-1`: its earliest file is newer than `modern-fla-c`'s
  result, and every autotune file in it dates from that run.
- **Which configs matter.**
  - Runs a and c matched although their `chunk_local_cumsum_scalar_kernel` and
    `l2norm_fwd_kernel` warp counts differed.
  - Every pair in different classes differed in the `chunk_fwd_kernel_o` tile (BK and
    BV 128 vs 64) or in the `l2norm_fwd_kernel` row block (BT 64, 32 or 8). Both change
    how a reduction is split.
  - On the legacy stack, l2norm BT and cumsum warp differences did not change the
    output.
- **Size of the effect.** Between classes, the minimum mean-vector cosine falls to
  0.99765 on pages and 0.99881 on text, which is comparable to FLA against Torch. The
  historical probe itself moves from 0.99187 (A and B) to 0.98778 (C).

So a daemon whose Triton cache starts empty or is cleared can embed the same file
slightly differently from an earlier index. Because the first process on a host fixes
the configs, the effect appears on a new host, after a cache wipe or after a Triton
upgrade.

## What the 0.999 floor means

The ABBA trial required a minimum mean-vector cosine of at least 0.999 between FLA and
Torch at matched batch shapes. At matched shapes, Torch is bit-identical to itself. But
indexing does not keep shapes fixed: it batches whatever files arrive together. That
already moves Torch's own vectors further than the floor allows:

- **Batch composition.** Moving the same items between caps 1 and 8 gives 0.9970–0.9974
  on pages and 0.9955–0.9959 on photos.
- **Stack upgrade.** Moving from Torch 2.10 to 2.15, with matching Transformers and
  FlashAttention builds, gives 0.99616 on pages at cap 1.

Against those, FLA's disagreement with Torch at matched shapes looks like this:
- **Pages: comparable.** 0.99686–0.99879 across all four FLA classes and both caps.
- **Photos: much closer.** 0.99931–0.99971.
- **Text: about the same or slightly further.** 0.99855–0.99918, against Torch's
  0.99914.

So the floor as preregistered cannot separate the kernels from variation that
production already accepts. The ABBA trial's FLA failure is not evidence of a kernel
defect.

**The production default stays Torch.** The agreement data no longer argues against
FLA, but it does not clearly favour it either:

- the preregistered promotion also requires held-out retrieval against Torch-built
  indexes, and that has not been run;
- text agreement is no better than Torch's batch noise; and
- modern FLA is not reproducible across hosts or cache wipes unless its autotune
  configs are pinned.

These questions are left to a separate, preregistered decision.

## Reproduction

| Arm | Environment | Kernels |
| --- | --- | --- |
| Legacy | The [#45 legacy environment](omnievie_gdn_blackwell_v1.md#reproduction): Torch `2.10.0+cu130`, Triton `3.6.0`, Transformers `5.17.0`, FLA `0.6.1`, FlashAttention `2.8.3`, no causal-conv1d | `--legacy-selection` reproduces the #45 FLA arm: Transformers' own selection, so native Gated DeltaNet, Torch convolution and FLA's default precision |
| Modern | The ABBA environment: Torch `2.15.0`, Triton `3.9.0`, Transformers `5.24.1`, FLA `0.6.1`, causal-conv1d `1.7.0`, FlashAttention `2.8.3.post2` | FLA goes through `select_gdn_kernel`, which sets the IEEE precision |

- **Processes and lock.** Each arm runs in a fresh process under the host GPU lock and
  takes one to four minutes.
- **Triton cache.** An arm autotunes from an empty Triton cache unless `--triton-cache`
  names a shared one.
- **Run directory.** All arms write to one run directory, so `summarize` can compare
  them.
- **Provenance.** Each run records the commit, whether the eval or source code was
  dirty, and the script's SHA-256.

```sh
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
unset FLA_TRIL_PRECISION TRITON_F32_DEFAULT
GPU_LOCK=/path/to/host/gpu.lock          # serializes GPU work on the host
DATASET=~/.cache/media-index/evals/public-bakeoff-v1/dataset.json
SNAPSHOT=~/.cache/huggingface/hub/models--tencent--OmniEVIE-4B/snapshots/5a23e3fef7af4c5938bb181eb5c6fbc7bf17e7b2
RUN_DIR=~/.cache/media-index/evals/runs/batch-parity-67
LEGACY=/path/to/legacy-venv MODERN=/path/to/modern-venv

arm() {  # arm <label> <venv> <torch|fla> [extra encode options]
    local label=$1 venv=$2 kernel=$3; shift 3
    flock --close "$GPU_LOCK" "$venv/bin/python" evals/omnievie_batch_parity.py encode \
        --dataset "$DATASET" --snapshot "$SNAPSHOT" --run-dir "$RUN_DIR" \
        --label "$label" --kernel "$kernel" "$@"
}
for rep in a b; do
    arm "legacy-torch-$rep" "$LEGACY" torch
    arm "modern-torch-$rep" "$MODERN" torch
done
for rep in a b c; do
    arm "legacy-fla-$rep" "$LEGACY" fla --legacy-selection
    arm "modern-fla-$rep" "$MODERN" fla
done
rm -rf "$RUN_DIR/shared-triton-cache"   # the shared arms must start from an empty cache
for rep in 1 2; do
    arm "modern-fla-shared-$rep" "$MODERN" fla --triton-cache "$RUN_DIR/shared-triton-cache"
done
uv run python evals/omnievie_batch_parity.py summarize --run-dir "$RUN_DIR" \
    --out evals/results/omnievie_batch_parity_v1.json
```

The [results JSON](omnievie_batch_parity_v1.json) records:
- the input hashes;
- for every run: package versions, resolved kernels, GDN and causal-convolution
  launches, Triton cache state, autotune winners, and the probe and ladder values;
- every within-run and between-run comparison.
