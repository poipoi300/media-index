# media-index Socket Protocol (v2)

Protocol v2 extends the [v1 NDJSON Unix domain socket protocol](socket-protocol-v1.md) on the
same socket (`$XDG_RUNTIME_DIR/media-index.sock` or `--socket <path>`) without breaking
existing v1 clients.

## Backwards-Compatible Version Detection (`hello`)

- Existing v1 clients never send `hello` and continue sending/receiving v1 NDJSON lines
  (`"protocol_version": 1`) with identical schemas and framing.
- v2-capable clients probe the daemon by sending:

```json
{"cmd": "hello", "client": "spatial-renderer", "protocol_version": 2}
```

- An older v1 daemon replies with `"ok": false` and `"error": {"code": "unknown_command", ...}`.
  Clients treat `unknown_command` on `hello` as a signal to fall back to protocol v1.
- A v2 daemon replies with `"protocol_version": 2`:

```json
{
  "protocol_version": 2,
  "ok": true,
  "supported_versions": [1, 2],
  "capabilities": [
    "binary_vectors_v2",
    "embed_paths",
    "score_paths",
    "search_paths",
    "sha256_change_detection",
    "known_digests_list"
  ],
  "embedding_spaces": {
    "image": {
      "space_id": "Qwen/Qwen3-VL-Embedding-2B:single_vector:v1:mean",
      "model_id": "Qwen/Qwen3-VL-Embedding-2B",
      "dimension": 2048,
      "dtype": "float32",
      "shared_with": ["video", "audio", "pdf", "document", "text"]
    },
    "video": { "...": "..." },
    "audio": { "...": "..." },
    "pdf": { "...": "..." },
    "document": { "...": "..." },
    "text": { "...": "..." }
  }
}
```

### `hello` Request Parameters

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `client` | `string \| null` | omitted | Optional client identifier for diagnostics. |
| `protocol_version` | `int \| null` | omitted | Optional client-preferred protocol version (`>= 1`). |
| `pool` | `"mean" \| "max"` | daemon default | Optional pooling mode whose `embedding_spaces` are reported. |

### Embedding Space Comparability (`embedding_spaces`)

`embedding_spaces` always includes entries for all six canonical modalities:
`image`, `video`, `audio`, `pdf`, `document`, and `text`.

Each modality object has:
- `space_id` (`string`): Canonical space identifier. Two modalities produce comparable
  vectors **if and only if** their `space_id` strings are identical.
- `model_id` (`string`): Backing encoder model identifier.
- `dimension` (`int`): Vector dimensionality `D`.
- `dtype` (`"float32"`): Element scalar type.
- `shared_with` (`list[string]`): Every *other* modality that shares the exact same `space_id`
  (empty `[]` when the modality lives in a distinct embedding space).

## Binary Vector Wire Contract (`binary_vectors_v2`)

Commands that support `"binary": true` (`embed_paths`, and optionally `vectors`) stream raw
IEEE-754 little-endian `float32` vectors directly on the Unix socket, avoiding JSON float
serialization and the 256 MiB JSON line cap.

### Exact Framing Layout

1. **Request** (client -> server):
   One UTF-8 JSON object terminated by a single `\n` (`0x0A`), capped at 16 MiB
   (`MAX_REQUEST_BYTES`). The daemon answers a longer line with `frame_too_large` and closes
   the connection, often while the client is still sending, so a client sees a broken pipe or
   reset unless it checks the size before sending (the Python clients do). Path sets of tens
   of thousands of files fit when `known_digests` is sent as a list (see `embed_paths`); split
   larger sets over several requests.
2. **Metadata Header Line** (server -> client):
   One UTF-8 JSON object terminated by a single `\n` (`0x0A`), capped at 256 MiB
   (`MAX_JSON_RESPONSE_BYTES`).
   - On error before streaming begins: `{"protocol_version": 2, "ok": false, "error": {"code": "...", "message": "..."}}` followed by `\n` and **0 binary bytes**.
   - On success: includes `"protocol_version": 2`, `"ok": true`, `"binary_streams": [...]`,
     and `"total_binary_bytes": N`.
3. **Raw Binary Payload** (server -> client):
   Immediately following the `\n` of the JSON metadata line, the server writes **exact `N`
   raw bytes** (`N == total_binary_bytes`) in bounded streaming chunks (default 2 MiB per
   `write`/`drain`).
   - **No trailing newline** after the binary payload.
   - **No inter-stream length prefixes or padding** between streams.
   - **No 256 MiB ceiling** on `total_binary_bytes`.
   - On a persistent connection, the byte immediately after byte `N - 1` starts the next
     response frame.

### Stream Descriptor Schema (`binary_streams`)

Each element of `binary_streams` describes one contiguous slice of the raw payload:

```json
{
  "stream_id": "s0",
  "space_id": "Qwen/Qwen3-VL-Embedding-2B:single_vector:v1:mean",
  "modality": "image",
  "dtype": "float32",
  "endianness": "little",
  "dim": 2048,
  "count": 12000,
  "byte_offset": 0,
  "byte_length": 98304000
}
```

Invariants guaranteed by the server (and validated by compliant clients):

- Streams are keyed by `(space_id, modality)` in first-seen order. Distinct `space_id`
  values are **never** mixed into the same stream.
- `dtype` is `"float32"` and `endianness` is `"little"` (IEEE-754 binary32, little-endian;
  in Rust, `f32::from_le_bytes`).
- `byte_length == count * dim * 4`.
- Streams are laid out contiguously in `binary_streams` order:
  - `binary_streams[0].byte_offset == 0`
  - `binary_streams[i].byte_offset == binary_streams[i - 1].byte_offset + binary_streams[i - 1].byte_length`
  - `sum(s.byte_length for s in binary_streams) == total_binary_bytes`
- Vector `k` (`0 <= k < count`, i.e. `item.vector_offset == k`) in stream `s` occupies
  raw payload bytes `[s.byte_offset + k * s.dim * 4 .. s.byte_offset + (k + 1) * s.dim * 4)`.

### Rust Client Parsing Sketch

```rust
// 1. Read header line up to '\n' (bounded by 256 MiB) using BufReader::read_line.
//    NOTE: Keep the same BufReader (or carry over buffered bytes after '\n') because
//    the kernel may deliver header + first binary bytes in one recv().
// 2. Parse JSON header; if !header.ok, return header.error (0 binary bytes follow).
// 3. Validate each stream's byte_length == count * dim * 4 and sum == total_binary_bytes.
// 4. For each stream in header.binary_streams:
//    read_exact(&mut buf[..stream.byte_length]) in bounded chunks and reinterpret or
//    decode 4-byte chunks with f32::from_le_bytes.
```

### Inline JSON Fallback (`"binary": false`)

When `"binary": false` (the default for simple JSON callers), vectors are returned inline as
JSON float arrays (`"vector": [f32, ...]`), `"binary_streams"` is `[]`, and
`"total_binary_bytes"` is `0`. If the JSON response would exceed the 256 MiB line limit,
the daemon returns an error envelope with `"code": "response_too_large"` instructing the
caller to re-run with `"binary": true`.

## Commands

All v2 path-set commands respect daemon shutdown/admission controls: once daemon shutdown
begins, new calls fail with `"code": "shutting_down"`.

### `embed_paths`

Embed an explicit mixed-modality list of paths (`image`, `video`, `audio`, `pdf`, `document`)
with streaming `sha256` change detection.

Request:

```json
{
  "cmd": "embed_paths",
  "paths": ["/abs/a.png", "/abs/doc.pdf", "/abs/clip.wav"],
  "persist": false,
  "device": "auto",
  "pool": "mean",
  "known_digests": {"/abs/a.png": "<64-hex-sha256>"},
  "binary": true
}
```

Parameters:
- `paths` (`list[string]`, required): File paths to process; response `items` preserve exact
  input order.
- `persist` (`bool`, default `false`): When `true`, commits embedded vectors and units to
  variant-scoped persistent SQLite tables (isolated from v1 folder index tables); when
  `false`, leaves persistent storage untouched and uses ephemeral caching only.
- `device` (`"auto" | "cpu" | "gpu"`, default `"auto"`): Requested compute device.
- `pool` (`"mean" | "max"`, default daemon pool): Pooling mode.
- `known_digests` (`dict[string, string] | list[string | null] | null`, default `null`):
  Previously embedded SHA-256 hex digests, either as an object mapping path to digest (looked
  up by the path as sent, then by its resolved path) or, when the daemon advertises
  `known_digests_list`, as a list with exactly one entry per `paths` entry, in the same order,
  where `null` means no digest is known (a length mismatch or non-string/non-null element
  returns `invalid_request`). The list form names each path once, which keeps a 50k-path
  request near half the size of the object form. The daemon computes a streaming SHA-256 of
  each regular file without loading the whole file into memory; if the known digest for that
  entry matches `sha256`, re-embedding is skipped (`status: "unchanged"`, `unit_count: 0`,
  `stream_id: null`, `vector_offset: null`, no vector bytes emitted). Replacing the file at
  the same path changes its SHA-256 and triggers re-embedding.
- `binary` (`bool`, default `false`): When `true`, omits inline `"vector"` fields and streams
  raw little-endian `float32` bytes after the header line.

Response header (`"protocol_version": 2`):

```json
{
  "protocol_version": 2,
  "ok": true,
  "device_used": "cpu",
  "items": [
    {
      "path": "/abs/a.png",
      "status": "unchanged",
      "modality": "image",
      "space_id": "...",
      "sha256": "...",
      "dim": 2048,
      "unit_count": 0,
      "stream_id": null,
      "vector_offset": null
    },
    {
      "path": "/abs/doc.pdf",
      "status": "ok",
      "modality": "pdf",
      "space_id": "...",
      "sha256": "...",
      "dim": 2048,
      "unit_count": 3,
      "stream_id": "s0",
      "vector_offset": 0
    }
  ],
  "binary_streams": [
    {
      "stream_id": "s0",
      "space_id": "...",
      "modality": "pdf",
      "dtype": "float32",
      "endianness": "little",
      "dim": 2048,
      "count": 1,
      "byte_offset": 0,
      "byte_length": 8192
    }
  ],
  "total_binary_bytes": 8192
}
```

Per-item `status` values:
- `"ok"`: Embedded successfully. Emits exactly one pooled file-level `float32` vector of
  length `dim` (at `stream_id` / `vector_offset` when `binary: true`, or inline `"vector"`
  when `binary: false`). `unit_count` is the total number of extracted multimodal units
  (for videos with decoded visual frames, the file-level vector pools visual `#vseg=` units
  while `#vaudio=` units remain stored for unit-level `search` / `search_paths`; if no visual
  frames decode, `#vaudio=` units are pooled as a fallback). Note that clients supplying
  `known_digests` receive `"unchanged"` until they clear cached vectors or re-sync: upgraded
  video rows bump `generation` immediately, whereas transparent image refreshes advance
  `updated_at` (visible via `vectors(since=...)`, without bumping `generation`) once
  `index_folders` re-embeds them, and unindexed ad-hoc paths require omitting `known_digests`.
- `"unchanged"`: Streaming `sha256` matched `known_digests`; skipped with no vector emitted.
- `"missing"`: File does not exist (`error` explains why).
- `"unsupported"`: Unknown extension or sensitive/hidden file (`error` explains why).
- `"error"`: Unreadable, non-regular file, or decode/encode failure (`error` explains why).

Per-file failures never abort the batch.

### `score_paths`

Score mixed-modality paths against one or more text queries, enforcing embedding-space
compatibility.

Request:

```json
{
  "cmd": "score_paths",
  "paths": ["/abs/a.png", "/abs/clip.wav"],
  "queries": ["red sunset", "blue ocean"],
  "device": "auto",
  "known_digests": null,
  "persist": false
}
```

Parameters:
- `paths` (`list[string]`, required): Paths to score.
- `queries` (`list[string]`) **or** `query` (`string`): Text queries to score against (a
  single `query` is normalized to `[query]`; supplying both is `invalid_request`).
- `device` (`"auto" | "cpu" | "gpu"`, default `"auto"`).
- `pool` (`"mean" | "max"`, default daemon pool).
- `known_digests` (`dict[string, string] | list[string | null] | null`, default `null`): Same
  forms as in `embed_paths`. When provided and a compatible file's SHA-256 matches, marks it
  `status: "unchanged"` with `scores: null`.
- `persist` (`bool`, default `false`).

Scoring: `score_paths` scores each file's layout vector by cosine with the query
(`scoring_mode` `cosine`, or the backend's own mode such as `cosine_mu_avg` for
OmniEVIE-4B). It does not use the MaxSim of the v1 text-axis commands `score_texts` and
`score_texts_paths`.

Space-compatibility invariant:
- Scores are computed **only** when the item's `space_id` equals the `"text"` encoder's
  `space_id`. Otherwise the item is marked `"status": "incompatible_space"` with
  `"scores": null` and an explanatory `"error"` message, without encoding it.

Response (`"protocol_version": 2`):

```json
{
  "protocol_version": 2,
  "ok": true,
  "query_space_id": "...",
  "model_id": "...",
  "dim": 2048,
  "scoring_mode": "cosine",
  "device_used": "cpu",
  "queries": ["red sunset", "blue ocean"],
  "items": [
    {
      "path": "/abs/a.png",
      "modality": "image",
      "space_id": "...",
      "status": "ok",
      "sha256": "...",
      "scores": [0.891234, 0.214567]
    },
    {
      "path": "/abs/clip.wav",
      "modality": "audio",
      "space_id": "clap-audio:single_vector:v1:mean",
      "status": "incompatible_space",
      "sha256": "...",
      "scores": null,
      "error": "Modality 'audio' uses embedding space 'clap-audio:single_vector:v1:mean', which is incompatible with text query space '...'"
    }
  ]
}
```

### `search_paths`

Search an explicit mixed-modality path set for a text query and return ranked unit-level hits
with structured provenance.

Request:

```json
{
  "cmd": "search_paths",
  "paths": ["/abs/report.pdf", "/abs/notes.md", "/abs/clip.wav", "/abs/photo.png"],
  "query": "quarterly revenue",
  "top_k": 50,
  "min_score": 0.25,
  "device": "auto",
  "modalities": ["pdf", "document", "image"],
  "persist": false
}
```

Parameters:
- `paths` (`list[string]`, required): Candidate files to search.
- `query` (`string`, required): Search query text.
- `top_k` (`int >= 0`, default `50`): Maximum number of ranked hits returned (clamped to `[1, 1000]`).
- `min_score` (`float | null`, default `null`): Optional minimum score threshold in `[0.0, 1.0]` (out-of-range values fail with `invalid_request`).
- `device` (`"auto" | "cpu" | "gpu"`, default `"auto"`).
- `pool` (`"mean" | "max"`, default daemon pool).
- `modalities` (`list[string] | null`, default `null`): Optional allowlist subset of
  `["image", "video", "audio", "pdf", "document"]`. Excluded paths are reported in `statuses`
  with `"status": "filtered"`.
- `persist` (`bool`, default `false`).

Response (`"protocol_version": 2`):

```json
{
  "protocol_version": 2,
  "ok": true,
  "query": "quarterly revenue",
  "query_space_id": "...",
  "device_used": "cpu",
  "hits": [
    {
      "path": "/abs/report.pdf",
      "modality": "pdf",
      "space_id": "...",
      "sha256": "...",
      "score": 0.93412,
      "page": 2,
      "box": [0.1, 0.2, 0.8, 0.4],
      "time_range": null,
      "snippet": "…<mark>quarterly</mark> <mark>revenue</mark> grew 18%…"
    }
  ],
  "statuses": [
    {
      "path": "/abs/clip.wav",
      "modality": "audio",
      "space_id": "...",
      "status": "filtered",
      "sha256": null,
      "error": "Modality 'audio' excluded by modalities filter"
    }
  ]
}
```

### `vectors` (`"binary": true` optional mode)

- When `"binary"` is omitted or `false`, `vectors` returns the exact v1 NDJSON response
  (`"protocol_version": 1`).
- When `"binary": true`, `vectors` returns a v2 binary response (`"protocol_version": 2`) with
  `items`, `binary_streams`, and `total_binary_bytes`, followed immediately by the raw
  little-endian `float32` streams using the exact same framing as `embed_paths`.

### `project_manifold` and `exemplar_axis`

- `project_manifold` accepts 3D methods (`tsne_3d`, `umap_3d`, `pacmap_3d`, `pca_3d`) and,
  when capability `"manifold_2d"` is advertised, 2D methods (`tsne_2d`, `umap_2d`,
  `pacmap_2d`, `pca_2d`) returning `(N, 2)` coordinates.
- When capability `"modality_alignment"` is advertised, both commands accept optional boolean
  `align_modalities`:
  - `project_manifold` defaults to `align_modalities: true` so mixed-modality catalogs align
    minority media cones (e.g. video vs. image) before fitting; single-kind catalogs are
    unaffected and share the same cache key.
  - `exemplar_axis` defaults to `align_modalities: false` so the returned `direction`,
    `mean_projection`, and `scale_p98` match raw stored vectors unless the caller explicitly
    opts in.
