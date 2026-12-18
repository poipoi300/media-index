# OmniEVIE-4B image-token cap: 1,024 vs 4,096 (`media-index#66`)

**Verdict: neither cap wins outright, so the default stays at 4,096 until the user chooses.**
- At 1,024, encoding is 3.8× faster on high-resolution photos and 5.5× faster on document pages.
- Neighbour and text-axis quality tie on the Netpad catalog.
- ViDoRe page retrieval is measurably worse at 1,024, by 0.010 nDCG@10. That is smaller than the 0.02 margin set before the run.

Two branches of the pre-registered rule hold at once:
- "1,024 is non-inferior on both primaries and clearly cheaper";
- "a primary favours 4,096 and 4,096 is non-inferior".

`report` applies the rule mechanically. The protocol is in [`evals/README.md`](../README.md). The options are on `#66`.

Machine-readable aggregates: [`omnievie_token_cap_v1.json`](omnievie_token_cap_v1.json), written by `report`. Code: [`../omnievie_token_cap.py`](../omnievie_token_cap.py).

The cap is `max_image_tokens` on `OmniEVIE4BBackend`. It sets the processor's pixel cap (`cap × 32 × 32`) for still images only; text and video are unaffected.
- **1,024** is the cap in the checkpoint's own `processor_config.json`.
- **4,096** is the cap `omnievie 1.0.0` overrides it with, and the current default.

## Which images change

The counts come from the processor's resize rule. The rule was checked against the real processor on 20 images with 0 mismatches, and against `transformers`' `smart_resize` on random sizes (`tests/test_omnievie_token_cap.py`).

| Set | Images | Unchanged | Changed | Visual tokens at 4,096 → 1,024 |
|---|---:|---:|---:|---:|
| Netpad catalog | 8,665 | 780 | 7,885 | 28.2 M → 8.3 M (median 4,015 → 999 per image) |
| Public bakeoff photos (Flickr30k) | 1,000 | 1,000 | 0 | 176 k (unchanged) |
| ViDoRe V3 pages | 2,470 | 0 | 2,470 | 9.1 M → 2.5 M (3,657 → 1,008 per page) |

## Primary results

| Measure | 4,096 | 1,024 | 1,024 − 4,096 [95% CI] | Margin |
|---|---:|---:|---:|---:|
| **P1** ViDoRe V3 page nDCG@10, all 533 English CS+HR queries, within the 2,470 pages | 0.721 | 0.710 | −0.010 [−0.019, −0.002] | 0.02 |
| **P2** Netpad creator precision@10, `mu_avg` neighbours (8,017 anchors, 217 leaf dirs) | 0.948 | 0.949 | +0.001 [−0.001, +0.004] | 0.01 |
| **Cost** Netpad photos, end-to-end files/s (64 images) | 2.32 | 8.93 | 3.8×, p = 0.002 | 20% |
| **Cost** ViDoRe pages, end-to-end files/s (24 pages) | 1.48 | 8.17 | 5.5×, p = 0.002 | 20% |

- **P1.** Per query, 136 queries are better at 1,024 and 186 worse. MRR moves 0.829 → 0.815 (−0.014 [−0.029, −0.001]). R@10 moves 0.974 → 0.979, with 3 queries better and none worse.
  - Both sides are ranked by the bakeoff's own fp32 gated MaxSim scorer, the same arithmetic as the index's stage 3, with ties broken by item id.
  - The paired bootstrap is 10,000 resamples over queries.
  - Every query's relevant pages are in the corpus.
- **P2.** The label is the creator folder. The bootstrap is clustered by leaf directory. The miscellaneous folder is excluded as anchors. Ties are broken by the lower index.
  - This proxy is near its ceiling: Qwen3-VL-Embedding-2B, the renderer's default model, scores 0.942 on it.

## Cost detail

Each side got one warm-up pass, then 6 timed passes in ABBA order. The test is a Mann–Whitney U permutation test; with 6 passes per side and no overlap between them, p = 0.002.
- **Inputs:** catalog images (4 runs of 16 consecutive files) and pages (2 runs of 12) were decoded into RAM, so decode is excluded.
- **What is timed:** each pass runs `encode_images_multi_vector`'s path, which covers processor resize, forward, Ward ST-HAC and int8 packing.
- **Configuration:** production batching (`max_batch_size = 8`, `peak_vram_mib = 12288`), the torch Gated DeltaNet path, and 4 torch threads.
- **Load:** the host's 1-minute load average was 17–52 on 32 cores. Other GPU processes held 1.2 GiB.
- **One model load:** both caps share one loaded model, with the processor swapped between passes. On the 64 images, the swapped 1,024 processor gives mean `mu_avg` cosine 0.99991 against a fresh 1,024 load. That matches the 4,096 rerun noise floor below.

Median seconds per pass:

| Workload | Cap | Preprocess | Forward | Ward | Total | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Catalog | 4,096 | 1.97 | 18.70 | 6.64 | 27.59 | 9,999 MiB |
| Catalog | 1,024 | 1.33 | 5.12 | 0.50 | 7.17 | 9,698 MiB |
| Pages | 4,096 | 0.78 | 11.24 | 4.25 | 16.26 | 9,921 MiB |
| Pages | 1,024 | 0.33 | 2.33 | 0.26 | 2.94 | 9,697 MiB |

- **Limiter:** the forward pass, at 68–79% of the time. Ward takes 24–26% at 4,096 and 7–9% at 1,024 (sklearn's Ward is quadratic in tokens).
- **Pipeline measured:** the sequential one at `b0c0b2c`. `#65`, since merged, overlaps Ward with the next batch's forward pass. Without Ward, preprocess plus forward still favours 1,024: 3.2× on photos (20.67 → 6.46 s) and 4.5× on pages (12.02 → 2.66 s).
- **Batching:** pages run 3 per batch at 1,024 against 1 at 4,096, and peak VRAM stays inside the 12 GiB budget.
- **Contended run:** the page encode, run under contention, agrees: 5.65 pages/s at 1,024 (all 2,470 timed) against 1.36 at 4,096 (854 pages timed after a resume). Peaks were 9,697 and 9,921 MiB.
- **Re-embedding cost** (excluding decode): the Netpad catalog takes about 16 min at 1,024 against about 62 min at 4,096.
- **What changing the default involves:** `OmniEVIE4BBackend.preprocess_version` does not include the cap today. A change has to add the cap to the version on purpose. That changes the space id, and every stored OmniEVIE image record re-embeds, unchanged images included.

## Descriptive (not part of the decision rule)

### How much the vectors move

- **`mu_avg` cosine between caps:** mean 0.981 (p1 0.948). Unchanged images give exactly 1.000.
- **Rerun noise floor:** re-encoding 64 catalog images at 4,096 at HEAD against the original 4,096 run gives cosine 0.99993 and neighbour overlap@10 of 9.89. The same 64 images between caps give 0.988 and 7.52.
- **Neighbour overlap@10 between caps:** 7.17 (p10 5, p50 7, p90 9) over all 8,665 images.
- **Overlap@10 with Qwen3-VL-2B neighbours:** 6.09 at 4,096 and 5.85 at 1,024. This measures agreement with another model, not quality.

The changes are real, but most top-10 neighbours stay the same.

### Other neighbour measures

- **Near-duplicates removed:** dropping neighbours with Qwen cosine ≥ 0.95 gives creator precision 0.943 at 4,096 and 0.945 at 1,024 (+0.002 [−0.001, +0.005]).
- **Symmetric multi-vector MaxSim neighbours** (500 anchors): 0.974 at 4,096 and 0.978 at 1,024 (+0.005 [+0.001, +0.008]). Overlap@10 between caps is 8.19.

### Text axes (Netpad)

There are 10 axes, fixed before the run in a private file. Per axis, Spearman between the caps' full-catalog scores is:
- 0.87–0.96 on the renderer path (`mu_avg` cosine);
- 0.72–0.96 on the search path (gated MaxSim).

**Blind judging.** The union of each side's top-20 was shown shuffled and numbered, without paths or side labels, to an in-session Opus judge. About 10% of items were shown twice; the judge agreed with itself on 45 of 46 repeats. The judge left 130 of the 800 picks unsure; these are left out of the precision on both sides. It refused none.
- After the review switched to index-ordered ties, sheet 1 showed different thumbnails. A fresh judge re-did that sheet.
- The other 9 sheets showed the same thumbnails under the same numbers, so their verdicts carried over.

| Path | Precision at 4,096 | Precision at 1,024 | Per-axis mean difference [95% CI, 10 axes] |
|---|---:|---:|---:|
| Renderer `mu_avg` | 0.612 | 0.597 | −0.007 [−0.034, +0.019] |
| Search gated MaxSim | 0.892 | 0.882 | −0.008 [−0.074, +0.044] |

### `public-bakeoff-v1` (100 queries per kind, one mixed corpus)

| Cap | Macro MRR | Photos | Pages | Videos | Text |
|---|---:|---:|---:|---:|---:|
| 4,096 | 0.744 | 0.962 | 0.889 | 0.251 | 0.874 |
| 1,024 | 0.733 | 0.962 | 0.863 | 0.231 | 0.874 |

Macro MRR changes by −0.011 [−0.023, −0.001].
- Photo, video and text records are identical on both sides. Each side encoded its own queries, so text MRR differs in the fifth decimal.
- Video MRR still drops because, at 1,024, page records outrank video items for video queries. Within kind, video MRR is 0.844 on both sides.

### Page-box localization

This is context only, because `#11` closed page boxes as not a reason to use OmniEVIE. [`omnievie_localization_v1.md`](omnievie_localization_v1.md) found that 1,024 cuts the no-box rate by 30.3 pp.

## Method notes

- **Netpad 4,096 records:** from the original run at `4405da9`. The 1,024 run uses the same decode with no EXIF transpose. The image-encode code path is unchanged since then, and the 4,096 rerun noise floor above confirms it.
- **Pages:** all 2,470 pages were re-encoded at both caps at `b0c0b2c` in one run directory. Photo, video and text records were copied from `public-bakeoff-v1` into both sides; the cap does not touch them.
- **`pages` queries:** encoded once and shared by both sides, because the text tower does not depend on the cap.
- **Protocol:** written before any 1,024 result and revised once after a two-seat review, still before any result. The revision added:
  - the 4,096 page re-encode instead of reusing old records;
  - grid-based counts of changed images;
  - nDCG@10 over all English queries as P1;
  - end-to-end cost;
  - axis judging as descriptive only.
- **Second run:** after the code review, `bench`, `pages`, `neighbours` and `axis` were re-run with fp32 scoring and index-ordered ties. P1 and P2 moved by less than 0.001. The first run's cost ratios were 3.9× and 5.6×.
- **Environment:** torch `2.10.0+cu130`, transformers `5.17.0`, flash-attn `2.8.3`, omnievie `1.0.0`, torch Gated DeltaNet path, RTX 5090. Every GPU step held the shared GPU lock.
- **Private outputs:** paths, folder names, axis texts, contact sheets and judgments stay under `~/.cache/media-index/evals/runs/token-cap-66*/`.
