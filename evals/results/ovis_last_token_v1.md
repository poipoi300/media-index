# Ovis last-token evaluation (`media-index#12`)

## MMEB-v3 NSynth test reproduction (2026-12-17)

**Pass.** The corrected Ovis encoder scored **97.9% Hit@1 (979/1,000)**, equal to the
published September submission and within the registered two-percentage-point tolerance.
One offline RTX 5090 run scored all 1,000 official queries against all ten instrument labels.
A separate recount matched each prediction to the official judgment and recovered 979 hits.
All 1,000 saved vectors were finite, 2,048-dimensional, and had L2 norms in
`[0.9999999, 1.0000001]`. [Published result](https://huggingface.co/spaces/TIGER-Lab/MMEB-Leaderboard/blob/43a1430e346c025fc7538ca1d10c6258e3d91913/scores/Ovis-Omni-Embedding-v1-3B.json)

The [registered protocol](../README.md#media-index12-ovis-last-token-reproduction-protocol-fixed-before-gpu-inference)
fixes the data, task instruction, ranking, and tolerance. The leaderboard identifies the model
release by name. The tested model and processor files match the first public September release.
The authors did not publish the exact placement of their NSynth instruction. This run places it
after the audio block in the user turn as specified in the protocol.

Measured on the pre-registration commit `56ee42c8fcb49ce0fe26cb4383e54f89e64d49ab`, with
PyTorch `2.10.0+cu130`, Transformers `5.17.0`, FlashAttention `2.8.3`, and driver `620.85.02`.
The process peaked at **10,802 MiB** of NVML memory. Free GPU memory started at 30,417 MiB and
stayed at or above 19,584 MiB when rounded to the nearest MiB. Two desktop rendering processes
were present. The NVML monitor saw no competing compute process in 193 samples.

### Artifact identities (SHA-256)

| Artifact | SHA-256 |
|---|---|
| `model-00001-of-00003.safetensors` | `3859069435a04d363906c0ad05a5fcf480917225de6686f3a37489a27241d9ad` |
| `model-00002-of-00003.safetensors` | `2ab4c3c8ab840be3614be89ac5521e6f6df48dce62a03adfac31cc83f0209ce4` |
| `model-00003-of-00003.safetensors` | `6eebd641ef74ae7f865f8ca817ccbf3c6fe20a1b9107f8085f2ec79b2b519556` |
| Canonical NSynth query-to-target mapping | `525ab3efd974862b4ac3e0a10a0a19c31f1272add9b3a9511fbcaa7d604db907` |
| Local NSynth result and predictions | `4216f3329658ea80d7aa3052d54f9c74dd35d7ba5390e1a376a3cc8d393eeefc` |
| Local NSynth query embeddings | `c4db948918cd28a409f20bcbc7be2d79c19d09a8fa123f78c538614a313b9299` |
| Local NSynth GPU occupancy record | `c1341fac8c58442c3abd6876ff104808ed95c649c4883cfc2c5bd023aa5f26d2` |

## Original retrieval reruns (2026-12-17)

The reviewed evaluator at `6b92bf7985a8cf6021030b4ba5c1bb8da6a2f29e` reran the original
prompts and ranked every recorded query.
The mixed run covered 4,770 items and 400 queries with zero missing items. The Clotho run covered
300 clips and 300 queries. The archived reports identify their inputs through the original dataset
manifests. The corrected runs also record digests of the media bytes. A CPU recount used the raw
rankings. The saved top 100 verified 393 first relevant ranks. The seven exact positions outside
the top 100 come from the stored rank fields. The Clotho recount used the saved ordered ranks.
The run did not save a Clotho score matrix.
Each row below describes one evaluation. The intervals use the original 10,000-resample paired
query bootstrap, stratified by kind for the mixed bakeoff. Four earlier attempts stopped when
the monitor detected an unverified foreign GPU context. The successful window reused the 1,000
photo and 1,344 page vectors checkpointed before those stops. All 4,770 mixed vectors and all
300 Clotho vectors passed the finite and unit-norm checks.

### Mixed bakeoff (#2)

| Condition | Macro MRR | Macro R@1 | Macro R@10 |
|---|---:|---:|---:|
| Historical Ovis | 0.165 | 0.128 | 0.235 |
| Ovis with last-token pooling | 0.793 | 0.722 | 0.913 |
| Historical OmniEVIE-4B | 0.742 | 0.672 | 0.863 |
| Historical WeMM-Embedding-4B | 0.766 | 0.698 | 0.883 |
| Historical Qwen3-VL-Embedding-2B | 0.781 | 0.693 | 0.932 |

| Kind | Historical Ovis MRR | Corrected Ovis MRR |
|---|---:|---:|
| image | 0.220 | 0.956 |
| page | 0.151 | 0.844 |
| video | 0.192 | 0.506 |
| text | 0.098 | 0.867 |

Corrected minus historical Ovis macro MRR was **+0.628 [+0.587, +0.668]**.
The difference against archived OmniEVIE was +0.052 [+0.024, +0.078]. The intervals
against WeMM +0.028 [-0.007, +0.061] and Qwen3-VL +0.012 [-0.018, +0.043]
both include zero. Corrected Ovis had the highest macro MRR point estimate. Archived Qwen3-VL
had the highest macro R@10, 0.932 compared with corrected Ovis's 0.913.
Video remains a gap against archived WeMM and Qwen3-VL, which scored 0.822 and 0.773
respectively against corrected Ovis's 0.506.

### Native Clotho cross-check (#3)

| Condition | MRR | R@1 | R@10 |
|---|---:|---:|---:|
| Historical native Ovis | 0.225 | 0.130 | 0.383 |
| Native Ovis with last-token pooling | 0.534 | 0.393 | 0.820 |
| Historical best text pipeline (OmniEVIE + Qwen3-Omni captions) | 0.301 | 0.187 | 0.563 |

Corrected minus historical native Ovis MRR was **+0.309 [+0.257, +0.361]**. Against the best
archived text pipeline the difference was **+0.233 [+0.184, +0.281]**. The original rule's
native-audio follow-up criterion was met.

### Resource evidence and run identities

The mixed run peaked at 26,228 MiB of process VRAM from NVML. The device had 30,356 MiB
free before loading, and 1,710 samples showed no competing compute. Free device VRAM fell to
4,137.6 MiB, exactly 41.6 MiB above the 4,096 MiB stop threshold. The original indexing
comparison used PyTorch's allocated-memory metric. The highest recorded allocation during
mixed corpus indexing in the successful resumed window was 14,175.5 MiB. That window's
allocator records omit the 1,000 photos and 1,344 pages encoded in earlier attempts.
The Clotho run peaked at 15,818 MiB of process VRAM from NVML. The device had 30,371 MiB
free before loading, and 116 samples showed no competing compute.
Desktop graphics contexts shared the device during these quality runs. The report draws no
timing or deployment conclusions from this window.

| Recorded input or result | SHA-256 |
|---|---|
| Mixed dataset manifest, canonical JSON | `328f3e5c921d4c50096d1151f4b03e82ab235819d8e114b31b78accccb49e3ab` |
| Mixed media digests in manifest order | `8abe333f3f9f813aa3a99c11c22b8f2d8f9bcf15198aa585b798cc82c69fe022` |
| Mixed result and raw rankings | `8a45a1623b5d091dcf2b525b7f53c62790f2bea4017abef8d5a9045f245c97a9` |
| Archived legacy Ovis mixed rankings | `8d2099bb9da9554720a9314d9e212e7cc7b45a9fe111bbd62f78fb13e1d58e6d` |
| Archived OmniEVIE mixed rankings | `3e0a8d35b8cd7ff4b00bf389adf03a530ebf88bea76d6c2f46705775e02b6a37` |
| Archived WeMM mixed rankings | `ef5e0adb0f2aec8c1de175e20aeae2b4ec7027b112e53debfc1172dd6f0fc216` |
| Archived Qwen3-VL mixed rankings | `3ff290720d9a13a72c0533c4d1cc0879bdfbef7403a1ee4cd63d1382f62f9c90` |
| Clotho corpus and ordered query manifest | `206f270d9fd982d168b767574013f0639ffde684f5172ae788adc6ad0c6df4f9` |
| Clotho WAV digests in corpus order | `3a7f45194fcf672ae8c636f3b58915d180357ceb67603ebf861b8577f38f6a24` |
| Corrected native Clotho result and raw ranks | `2c98c9e75f88406762958fd9f08c8e4f90fa3fe5d0d99f5b4d702d931e1153b9` |
| Archived audio bakeoff ranks | `94d52452fcbca1965e93bab6513878ade14d3df3e93c2bb3d3a69b00a497ecae` |
| Mixed sampled GPU occupancy | `f3e1d7deea5868190349cfe8174d46d1296a4e730ca4694676da9889d63db0a1` |
| Clotho sampled GPU occupancy | `45430d52204f35bd5936591405099afcec147d24c6f935954abaa1c64a14898c` |
