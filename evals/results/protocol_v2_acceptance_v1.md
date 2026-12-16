# Socket protocol v2 acceptance (`media-index#18`)

End-to-end proof of `evals/protocol_v2_acceptance.py` against the real `MediaIndexServer` and `MediaIndexClient` with deterministic CPU-only encoders and synthetic mixed-modality files (no models, no private corpus), constrained to 2 CPU cores (`taskset -c 0,1`, `CPUQuota=200%`, single-threaded BLAS/OMP/Rayon) and 4 GiB RAM (`MemoryMax=4G`, `MemorySwapMax=0`).

Raw machine-readable report: [`protocol_v2_acceptance_v1.json`](protocol_v2_acceptance_v1.json).

## Configuration

| Setting | Value |
|---|---|
| Corpus size | 50,000 files (10,000 each: `image`, `video`, `audio`, `pdf`, `document`; 3,731,545 B) |
| Shared visual/text space | `acceptance-visual-v1:single_vector:v1:mean` (1536-D float32) |
| Distinct audio space | `acceptance-audio-v1:single_vector:v1:mean` (1152-D float32) |
| Daemon JSON line cap | 268,435,456 B (256 MiB) |
| Replacement pass | 500 files (1%: 250 rename, 250 in-place same-inode/same-size/same-mtime; 100 per modality) |
| Pre-v2 fallback daemon | `7719f24cbad581edc2c69cbab5b54a1ff9e4e24a` (`git archive`) |
| Runtime | Python 3.12.16, NumPy 2.5.5, CPU cores `[0, 1]`, 4 GiB memory cap |

Note: Request and JSON-header byte totals scale with `--workdir` path length. The recorded run used ~225-character file paths (representative of nested media libraries), which pushes the legacy object-form `known_digests` request past the 16 MiB cap (`26,270,096 B > 16,777,216 B`) while the aligned list form stays under it (`14,810,096 B`). Shorter paths such as `--workdir /var/tmp/mi-v2-accept` produce smaller request and header sizes with identical binary vector totals.

## Results

| Check | Measured | Outcome |
|---|---:|---|
| `hello` handshake | `protocol_version: 2`, `supported_versions: [1, 2]`, shared visual vs distinct audio spaces, `known_digests_list` advertised | Pass |
| Binary `embed_paths` (50k items) | 50,000/50,000 `ok`, 50,000 encoded, 50,000 bit-exact vectors; 23,355,584 B JSON header; **291,840,000 B (278.32 MiB)** raw float32 across 5 contiguous streams (60.95 s) | Pass (crosses 256 MiB ceiling) |
| Inline JSON `embed_paths` (50k items) | Refused with `response_too_large` directing callers to `"binary": true` (51.22 s) | Pass |
| SHA-256 replacement pass (50k paths) | 500 `ok` / 49,500 `unchanged`, 500 encoded, 2,918,400 B binary verified bit-exact; aligned list `known_digests` request = 14,810,096 B vs 26,270,096 B object form (cap 16,777,216 B) (19.40 s) | Pass |
| v1 commands on v2 daemon | `status`, `embed_images` (3 inline vectors), `vectors` kept `protocol_version: 1`; unknown command returned `unknown_command` | Pass |
| Pre-v2 daemon fallback (`7719f24`) | `hello` returned `unknown_command`; fallback v1 `status` and `embed_images` (raw NDJSON and `MediaIndexClient`) succeeded | Pass |
| Peak RSS (client + daemon) | 475.0 MiB + 576.2 MiB = **1,051.2 MiB** (budget 4,096.0 MiB; total elapsed 155.4 s) | Pass |

## Binary streams (`embed_binary`)

| Stream | Modality | Embedding space | Dim | Count | Bytes |
|---|---|---|---:|---:|---:|
| `s0` | `image` | `acceptance-visual-v1:single_vector:v1:mean` | 1536 | 10,000 | 61,440,000 |
| `s1` | `video` | `acceptance-visual-v1:single_vector:v1:mean` | 1536 | 10,000 | 61,440,000 |
| `s2` | `audio` | `acceptance-audio-v1:single_vector:v1:mean` | 1152 | 10,000 | 46,080,000 |
| `s3` | `pdf` | `acceptance-visual-v1:single_vector:v1:mean` | 1536 | 10,000 | 61,440,000 |
| `s4` | `document` | `acceptance-visual-v1:single_vector:v1:mean` | 1536 | 10,000 | 61,440,000 |
| **Total** | | | | **50,000** | **291,840,000** |
