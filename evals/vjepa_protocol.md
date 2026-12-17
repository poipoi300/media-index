# V-JEPA 2.1 video embedding evaluation

This protocol for [#28](https://github.com/poipoi300/media-index/issues/28) freezes the
evaluation before model inference. The CPU checkpoint audits existing public inputs and
scores offline vector fixtures. Adoption requires real model evidence and a separate
integration check.

## Cohorts and reuse

Use the 300 MSR-VTT clips from the PCA gate, selected by `pca_gate.bakeoff_items`, and
join the cached [MSR-VTT 1K-A metadata](https://huggingface.co/datasets/friedrichor/MSR-VTT/tree/c1af215a96934854f42683c19c51391aaee6f962)
by `video_id`. The cache audit found 20 categories, 286 original YouTube sources (14
sources with two clips each), and 300 distinct clip SHA-256 digests. The source annotations
span 10 to 30 seconds with a median of 13.355 seconds. They describe source intervals,
so frame sampling uses the decoded clip timeline. The 300 local clip files total
63,939,974 bytes. The dataset mirror declares no license. Confirm permitted evaluation use
before model runs and keep the existing media local.

The [MomentBench Blender cohort](README.md#media-index14-video-timestamp-localization)
already has five CC BY source films with verified provenance. Its 96 labeled moments
make it suitable for a licensed input smoke test. Five films cannot supply the
source-disjoint action judgments required for the natural-motion gate.

| Input | Audit SHA-256 |
| --- | --- |
| MSR-VTT `msrvtt_test_1k.json` | `6e937737375f77bffc939ba336001e0328fafdc1c844868a5e158ce4de4ce81f` |
| Public bakeoff `dataset.json` as audited (includes local paths) | `46b71b1f33dc0cacc64fd7f3c07ed35ae86078690746befa65e29bd8ef7b3b33` |
| Sorted clip `item_id<TAB>sha256<LF>` lines | `597df2889b7fdf8b3d6c5fa3beb8c0915771d0c9de28f5afb5a96d3ffb706e9f` |
| Sorted video IDs as a compact JSON array | `01d59e2f367a2921a5aebfb49bcd16cb7209d55af9b039912f45e41e0a98e5c7` |
| Sorted mixed IDs as a compact JSON array | `34f0e860d45ac55010eba7786297d6d3b0b1b022ebf7d83063fa5edd90ca1612` |

The 700-item mixed cohort contains those 300 clips plus 100 photos, 100 CS pages,
100 HR pages and 100 abstracts. All selected paths existed. The prior OmniEVIE and
Qwen bakeoff artifacts cover the cohort. Qwen's bakeoff used the SentenceTransformer
document path, so the quality comparison requires fresh native video vectors. The
production `weighted_mix` intersects component paths. With a video-only V-JEPA space,
the eligible mixed layout is 300/700 (42.9%) before encoding failures. Report that
coverage and compare geometry on identical video IDs. Preserving all 700 items in one
blended map would require a different product contract.

## Encoders and quality gates

Freeze one 16-frame evenly spaced sample across each decoded clip, in timestamp order,
with its exact reverse. Persist the clip digest, timestamps and sampled frame indices
beside the model revision, weights digest, preprocessing, baseline path, pooling and
vector artifact digest. Exclude synthetic filename/fallback `#vseg` units. Every arm
must produce a finite nonzero vector for both orders of every clip. A decode or encode
failure leaves the model comparison incomplete.

- **V-JEPA mean (primary).** L2-normalize the global mean of the final spatiotemporal
  tokens from ViT-B/16 at 384 px.
- **V-JEPA hierarchical (diagnostic).** L2-normalize the pooled concatenation of the
  four upstream normalized feature levels. This arm cannot replace the primary after
  scoring. Adopting it would require a new held-out cohort.
- **Qwen3-VL-Embedding-2B.** Use the same native video forward as `#vseg`, on the
  matched sample with real clip duration. Report the matched-frame constraint.
- **DINOv2 with registers, large.** Mean-pool per-frame embeddings from the shipped
  image path. Verify that both orders contain the same frame IDs with the same
  multiplicities. Pool in canonical chronological order once and reuse that vector
  for both orders. This gives chance performance on the direction proxy.

Sort original sources by SHA-256 of `20261217:<YouTube ID>`, breaking ties by source
ID. Alternate sources between a fixed query set and gallery, starting with queries.
This assigns 144 clips to queries and 156 to the gallery, 143 sources on each side.
The primary metric is cross-source direction agreement. For each query, compare its
cosine similarity to both directions of each gallery clip in the same coarse category.
Give a point if the gallery direction matching the query scores higher, half a point
for a tie within `1e-10`, and zero otherwise. Average both query directions and the
eligible gallery comparisons, then average query clips within each source and weight
query sources equally. Report chronological and reversed results as well. Report paired
95% percentile intervals over 10,000 fixed-gallery query-source bootstraps (seed
20261217). Uncertainty is conditional on this gallery. This is a temporal-order proxy.
Coarse category membership groups comparisons and does not label specific motions.

- **Proxy gate.** Mean pooling must achieve at least 60% direction agreement, at least
  5 percentage points above each baseline, with the lower paired 95% bound above zero
  for each difference. DINOv2 must give exactly 50% under the stated tie rule. An
  eligible query with no same-category gallery clip invalidates the comparison. The
  normalized DINOv2 vectors must also agree between orders within `1e-10` per component.
  Apply a numerical tolerance of `1e-12` at the offline gate boundaries.
- **Category and layout.** Report forward cosine precision@5 on the fixed split and
  5-NN category agreement in 3D PCA for chronological vectors. Precision@5 gives
  fractional credit to scores within `1e-10` of the cutoff when they share the
  remaining slots. Score Qwen,
  DINOv2, both candidate pools and the Qwen/primary equal-weight mix on the same clips.
  The offline PCA metric uses the historical PCA gate geometry. Evaluate production
  `pca_3d` coordinates before making claims about the displayed layout.
  Exclude every neighbor from the query's original YouTube source for the decision
  metric. Report leave-one-out without that mask for comparison to the historical gate.
  Report the majority-category control for PCA. Require mean-pool cosine precision@5
  within 2 points of Qwen and mixed 3D PCA agreement within 2 points of Qwen. Report
  3D t-SNE as a diagnostic on those same chronological vectors with the project's fixed
  seed and default t-SNE parameters, using the same source-masked 5-NN layout metric.
- **Natural motion gate for adoption.** Freeze at least 100 query sources and a
  source-disjoint gallery with action or motion judgments before scoring. Each query
  needs a source-disjoint same-action positive and an appearance-matched different-motion
  negative. Score cosine preference for the positive with half-credit ties, averaged
  over query sources. Require the mean pool to beat each baseline by at least 5 points,
  with the lower bound of each paired 95% query-source bootstrap interval above zero.
  Use these frozen triplets in 3D PCA as well, scoring Euclidean preference for the
  positive. Require at least a 5-point gain for the equal-weight mix over Qwen with the
  same paired lower bound above zero. Report t-SNE preference as a diagnostic. Reversal
  probes and coarse categories cannot supply the judgments. An unavailable or
  underpowered natural-motion comparison leaves the adoption gate open.

## Offline scoring

`python -m evals.vjepa_eval` uses NumPy and the existing PCA gate, with no model imports.
Supply one `.npz` per encoder or pool, with Unicode `ids` matching the catalog `item_id`
values and two real numeric matrices keyed `forward` and `reverse`. Each matrix has one
row per ID. The score aligns archives by clip ID and rejects duplicate IDs, missing or
unexpected clips, shape mismatches and invalid vectors. It verifies the frozen metadata,
video IDs, and mixed IDs before scoring. The catalog can be relocated because its absolute paths
are excluded from the cohort check. Save vector generation metadata alongside the
archives. The scorer records SHA-256 digests of the bytes it parsed. It measures the supplied
vectors, so encoder provenance is checked separately from score computation.

```sh
uv run --frozen python -m evals.vjepa_eval \
  --dataset "$DATASET_JSON" --metadata "$MSRVTT_METADATA_JSON" \
  --qwen "$QWEN_NPZ" --dinov2 "$DINOV2_NPZ" \
  --vjepa-mean "$VJEPA_MEAN_NPZ" --vjepa-hierarchical "$VJEPA_HIERARCHICAL_NPZ" \
  > "$PRIVATE_RUN_DIR/vjepa_scores.json"
```

The JSON contains the proxy, cosine category and PCA decisions. The t-SNE diagnostic,
natural-motion comparison and live resource measurements are subsequent parts of the
protocol. Passing the offline fields alone never advances the production model gate.

## Model and resource gates

The planned encoder is the MIT-licensed [ViT-B/16 safetensors conversion](https://huggingface.co/mnmly/vjepa2.1-vit-base-384/tree/ee3ee8b2a67ed07ca2aa0eb1b95593e1bc16613d)
at revision `ee3ee8b2a67ed07ca2aa0eb1b95593e1bc16613d`, `model.safetensors`,
347,347,384 bytes, SHA-256 `e89509a1d64dbd117b17d5c32a1d0b1892d3698d75249e4a001cb490ca7e4017`.
The registry advertised that size and digest at the pinned revision. The MIT license
blob matches upstream. Verify the downloaded bytes before loading them.
The conversion's model card traces it to [Meta's V-JEPA 2.1 implementation](https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812).
Use a reviewed local encoder with strict tensor loading, verify the weight digest, and
prove parity with the 2.1 architecture before measurement. The repository's current
Transformers dependency exposes the 2.0 architecture, and its
[native 2.1 reader](https://github.com/huggingface/transformers/pull/45497) is pending
upstream. Avoid Torch Hub, pickle and
model-repository Python execution. Pin the [Qwen baseline](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda)
at `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` and
[DINOv2](https://huggingface.co/facebook/dinov2-with-registers-large/tree/e4c89a4e05589de9b3e188688a303d0f3c04d0f3)
at `e4c89a4e05589de9b3e188688a303d0f3c04d0f3` (both Apache-2.0).

With a coordinated RTX 5090 slot, run one model at a time, batch size one, on the
32 lexicographically first clip IDs for the resource trials. Use warmed models and
the same decoded inputs per arm, and include decode, preprocessing and consumed
embedding outputs in end-to-end throughput. Record decode and forward separately,
synchronizing timed CUDA work. Use six blocks per arm in three ABBA cycles for each
candidate-versus-baseline comparison. Exclude warm-ups, monitor competing processes
during each trial and abandon a contaminated comparison. Report the median, range,
errors and the limiter from an untimed profiling pass. Use these blocks for the absolute
resource gates and descriptive paired differences. A relative speed claim requires a
separately preregistered comparison with enough randomized independent blocks to test it.

- **GPU.** At least 5 clips/s median end to end, no failed clips and at most 6 GiB
  incremental device VRAM over the idle process baseline. Record both device- and
  allocator-level peaks. After `unload_gpu()`, the model must return at least 95% of
  its incremental device allocation and remain within 256 MiB of that baseline.
- **CPU fallback.** Warm p95 end-to-end latency at most 5 seconds per clip on three
  CPU threads. Compare matched FP32 CPU and deployment-dtype GPU vectors with median
  cosine at least 0.999 and minimum cosine at least 0.995, and at least 90% mean
  overlap of their top-five cosine neighbor sets on the resource slice.

A failed quality or resource gate is a no-go. A missing model run, model parity check,
natural-motion cohort or required comparison is inconclusive. The proposed slot budget
is 12 GiB of VRAM, 3 GiB of private scratch, and 45–90 minutes including qualification
and timing. These are planning estimates. Keep the public input caches read-only and
checkpoint run outputs in private scratch at least every 2 minutes.
