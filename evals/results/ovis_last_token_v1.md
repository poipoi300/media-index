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

## Retrieval reruns

The original #2 mixed bakeoff and #3 native Clotho audio check await a separate GPU window.
The archived dataset manifests and Ovis rankings still matched their checksums after NSynth.
