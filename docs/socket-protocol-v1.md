# media-index Socket Protocol (v1)

`media-index` serves newline-delimited JSON (NDJSON) over a Unix domain socket at
`$XDG_RUNTIME_DIR/media-index.sock` (or `--socket <path>`). Each line sent by a
client is one JSON request object; the server replies with one JSON response
object on a single line.

## Versioning & Envelope

- Every response includes `"protocol_version": 1` and `"ok": true | false`.
- Failed requests return:

```json
{"protocol_version": 1, "ok": false, "error": {"code": "invalid_request", "message": "..."}}
```

## Layout Space Identity

Every vector-producing or text-scoring response includes:

- `layout_space_id`: canonical string `"{model_id}:{representation}:{preprocess_version}:{pool}"`.
  Treat it as an opaque key: a hybrid backend's representation (`hybrid:{retrieval}+{layout}`)
  holds a colon of its own, so splitting the id on `:` does not recover its parts.
- `model_id` (string or `null`): embedding model identifier. For a stored space other than
  the active one, it is the model its files record, or `null` when none records one (files
  stored by older versions whose unit records do not identify the space's model) or they
  record different models; a weighted mix of spaces (`space_weights`) has no single model and
  reports `null`.
- `dim`: integer vector dimension

`embed_images` and `vectors` are guaranteed to return vectors in the exact same
`layout_space_id` whenever called with the same `pool` (`"mean"` default, or `"max"`).

## Commands

### `status`
Request: `{"cmd": "status"}`

Response fields:
- `indexing`: `{"state": "idle"|"running"|"paused", "indexed_files": int, "indexed_units": int, "counts_by_kind": {kind: int}, "failed_files": int, "failed_paths": {path: error}, "total_estimated": int, "roots": [str], "runs": [run], "queued": [[str]], "requests": [request], "instance": str}`
- `runs`: one entry per `index_folders` request still running, from the moment it starts (including while it waits for older requests), `{"request": int, "roots": [str], "state": "running", "scanning": bool, "total_files": int, "total_bytes": int, "done_files": int, "done_bytes": int}`. `roots` are the resolved folders the request names. While `scanning`, it still waits its turn or walks them and `total_*` are 0; then `total_*` are the files it found to index (new, changed, or re-piped, as `estimate`'s `pending_*`) at the sizes the walk found, and `done_*` those it has finished, indexed or failed, counted at those sizes. A run leaves the list when its request ends on the server, including when it pauses; a client closing its connection does not end it.
- `queued`: the resolved roots of each paused request waiting for `resume`, in the order they came in, which is the order `resume` runs them. Entries stay lists of roots for existing clients; each request's id is in `requests`, whose `paused` entries are these, in the same order.
- `requests`: every `index_folders` request (either `wait`) that has not ended, plus those that ended in the last 10 minutes (at most 64 of them: once more have ended, the earliest to end is dropped first; one not ended is never dropped), in id order: `{"request": int, "roots": [str], "state": "waiting"|"running"|"paused"|"done"|"failed", "scanning": bool, "total_files": int, "total_bytes": int, "done_files": int, "done_bytes": int, "error": str | null}`. `roots`, `scanning`, `total_*` and `done_*` are as in `runs`, which lists the `waiting` and `running` requests; `queued` lists the `paused` ones.
  - `waiting`: waits for older requests to end or be queued. `running`: its turn came; it walks its folders (`scanning`, `total_*` 0), indexes, or holds for a GPU `yield_block` lease.
  - `paused`: queued by a pause, under the same id; `total_*`/`done_*` stay as when it paused, and `resume` runs it again, walking anew.
  - `done`: ended normally, also with nothing to do or after its `steps`. `failed`: ended with an error, which `error` gives (`"cancelled"` when the server cancelled it, as it does each request waiting its turn or running when it stops). Either way its turn passes to the next request.
  - Ids are positive integers, increasing, unique within an `instance`.
- `instance`: a random string fixed for the daemon process's life. When it changes, the daemon restarted and every request id held is gone.
- `gpu`: `{"gpu_resident": bool, "driver_vram_free_bytes": int | null, "peak_vram_mib": int, "active_gpu_rpcs": int, "active_leases": [{"lease_id", "client", "purpose", "expires_in_s", "active_job"}]}`
- `backend`: `{"model_id": str, "representation": str, "dim": int, "default_layout_space_id": str}`

### `add_root` / `remove_root` / `list_roots`
- `{"cmd": "add_root", "root": "/abs/dir", "excludes": ["sub"], "include_code": false, "deepseek_ocr": false}`
  Registers or updates a folder root. Code extensions are skipped unless `include_code` is `true`.
- `{"cmd": "remove_root", "root": "/abs/dir"}`
  Removes the folder registration and purges all indexed files, units, vectors, and FTS5 rows under it. Fails with code `busy` while a running or queued `index_folders` request covers the folder (names it, a folder inside it, or one around it), which would write there again.
- `{"cmd": "list_roots"}`
  Returns registered folder configurations.

### `estimate`
Request: `{"cmd": "estimate", "roots": ["/abs/dir", ...], "excludes": ["sub"], "include_code": false, "device": "auto"}`

Roots are resolved and each counted once; a missing root is allowed and counts nothing, while one that cannot be resolved (a symlink loop, a path with a NUL, or a `~user` naming no user) fails the request with `invalid_request`. Without `excludes`, each root uses its registered exclusions, or, inside a registered folder, that folder's (as absolute paths); a root that one of those inherited exclusions covers counts nothing. `index_folders` treats `roots` and `excludes` the same way. Optional `device` (`"auto"`, `"gpu"`, `"cpu"`, default `"auto"`) selects the target device for estimation and fails with `gpu_unavailable` if `"gpu"` is requested on a CPU-only daemon.

Response: `{"roots": [str], "counts": {"image": int, "pdf": int, "document": int, "audio": int, "video": int}, "total_files": int, "total_bytes": int, "total_bytes_by_kind": {kind: int}, "pending_files": int, "pending_bytes": int, "pending_counts": {kind: int}, "pending_bytes_by_kind": {kind: int}, "estimated_device": "gpu"|"cpu", "cold_load_seconds": float, "estimated_seconds": float}`. `pending_*` are the files `index_folders` would process now: new files, changed ones (size or mtime), and ones whose pipeline changed; an unchanged file that failed under the same pipeline is not pending. One-time legacy transparency refreshes are detected during `index_folders` rather than stat-only `estimate`. `estimated_seconds` estimates pending work only (0.0 when nothing is pending) using persisted SQLite EWMA throughput keyed by `(pipeline_key, device, kind)` when available, falling back to size-, device-, and pipeline-aware cold-start priors, plus `cold_load_seconds` for each unloaded model required on the device(s) selected for the pending kinds. For mixed batches where non-audio work runs on GPU while audio/video falls back to CPU, `estimated_device` reports the non-audio embedding device (and reports the audio device when only audio/video are pending), while `cold_load_seconds` accounts for every unloaded model needed across both devices. `roots` are the resolved roots, each once, in request order, as `index_folders` registers them and lists them in `status` `runs` and `queued`; a root an inherited exclusion covers is listed too.

### `index_folders`
Request: `{"cmd": "index_folders", "roots": ["/abs/dir", ...], "excludes": [], "steps": int | null, "batch_size": 32, "include_code": false, "wait": true}`

Each root is registered with the exclusions it was indexed with: `excludes` when given, else as for `estimate`, so indexing a registered folder again without `excludes` keeps its own. Requests run one at a time, whatever their folders, in the order they came in: a request waits for every older one to end before it reads folder settings or walks, and `status` lists it as a `scanning` run meanwhile. A request made while paused is queued at once (`status` lists it under `queued`, with the folders resolved when it came in) and replies `"state": "paused"`. One already waiting when the pause comes stays in `runs` until every older request has ended or been queued; then it is queued behind them, without walking, and replies `"state": "paused"`. A request paused mid-run keeps its place, ahead of newer ones. While a GPU `yield_block` lease is active, a `"device": "gpu"` request holds where it is, still in `runs` and ahead of newer requests, and goes on once the lease ends; an `"auto"` one runs on the CPU. `resume` runs the queue in order; a request made meanwhile waits for it.

Indexes up to `steps` batches (or until complete when `steps` is omitted/null) across images (with fast OCR), PDFs (born-digital per page, fast OCR for scanned pages), documents (chunked stretches with character offsets), audio (overlapping 30 s windows), and video (60 s visual segments + 30 s audio windows).
Persists progress per file so pause/kill/resume never loses more than the in-flight item.

With `"wait": true` (the default) the reply comes when the request ends or pauses, with the counts above.

#### `"wait": false`
Request (the other fields as above):

```json
{"cmd": "index_folders", "roots": ["/listed/dir"], "wait": false,
 "confirm": {"above_bytes": 30000000000}, "confirmed_roots": ["/resolved/dir"]}
```

The reply comes at once; the request then runs in the background exactly as a `"wait": true` one does (same order, walk, prune, indexing, pause, `resume` and lease behaviour), and `status` `requests` follows it by id. Roots are resolved and checked first, as above (`invalid_request` for a loop, a NUL, an unknown `~user`).

- **Joining.** When an unfinished (`waiting`, `running` or `paused`) request, made with either `wait`, has the same resolved roots, as a set, and the same other fields (`excludes` given or not and its list as given, `include_code` given or not and its value, `steps`, `batch_size`, `pool`, `device`), nothing new starts and the reply names it: `{"request": int, "instance": str, "state": "waiting"|"running"|"paused", "roots": [str], "joined": true}`, with that request's `roots`, plus `pending_files`/`pending_bytes` when `confirm` was given and the request it joins started while this one was estimated. No consent is asked for a join.
- **Consent**, only with `confirm` (`above_bytes`: a non-negative integer, required). The request is estimated as `estimate` estimates it, off the event loop, whenever `confirm` is given: its folders as resolved for the request, not resolved again, and pending for its own `pool`, so the estimate counts the work the request would do. Size consent is judged on the estimate taken when the request is admitted; a folder that changes between that estimate and the run's walk is not judged again. Unless `confirmed_roots`, as a set of strings, equals the resolved roots, each resolved root is checked, and `why` lists, in this order, each check that applies:
  - `"root"`: it is `/`;
  - `"home"`: it is the daemon user's home folder (`$HOME`, else the password database's), resolved;
  - `"network"`: the filesystem it lies on is `nfs`, `nfs4`, `cifs`, `smb3`, `smbfs`, `9p`, `afs`, `ceph`, `glusterfs`, `lustre`, `fuse.sshfs`, `fuse.rclone`, `fuse.s3fs` or `fuse.gcsfuse`; any other FUSE subtype is local. That filesystem is the visible mount around it in `/proc/self/mountinfo`, found as a path lookup finds it: from the top, by mount and parent ids, into the mount nearest the top of the path at each step (the last of those on one point). A mount covered by a later one on the same point or one around it is hidden. Fields are split on single spaces only, and only the escapes `\040`, `\011`, `\012` and `\134` are decoded;
  - `"size"`: the request's total `pending_bytes` exceeds `above_bytes`.

  If any applies, the reply is `{"state": "needs_consent", "why": [str], "roots": [str], "pending_files": int, "pending_bytes": int}` and nothing starts. To go ahead, repeat the request with `confirmed_roots` set to the `roots` shown; if a listed path now resolves elsewhere, the sets differ and consent is asked again for the new folders. An identical request that started while this one was estimated is joined instead.
- Otherwise a new request starts: `{"request": int, "instance": str, "state": "waiting", "roots": [str], "joined": false}`, plus `pending_files`/`pending_bytes` when `confirm` was given. A new request has not taken its first step when the reply is made, so it is always `waiting`; `status` shows it move on.

Every reply that names a request, new or joined, gives `instance`: the daemon's, as `status` `indexing.instance` reports it. Ids are unique only within an `instance`, so a client follows `request` only while `status` reports that same `instance`; once it changes, the daemon restarted and the request is gone, even if a new one now has its id.

`confirm` and `confirmed_roots` are refused (`invalid_request`) with `"wait": true`; without `confirm`, `confirmed_roots` is ignored.

### Shutdown
When the daemon begins to stop, it first stops admitting indexing: from then on `index_folders` (either `wait`) and `resume` fail with code `shutting_down`, and so does a `"wait": false` request whose consent estimate ends after that. It then cancels every request waiting its turn or running, whatever started it (a `"wait": false` request, a `"wait": true` one, or `resume` running the queue), and waits for each to stop, its folder walk included, before it drains clients and closes the index. Each ends `failed` with `"cancelled"`; paused requests stay queued until the daemon exits. A client whose connection the daemon closes before its reply is written sees the connection end (EOF) instead of a `shutting_down` error; treat either as the daemon going away and ask again once it is back (a new `instance`).

### `pause` / `resume`
Request: `{"cmd": "pause"}` / `{"cmd": "resume"}`

Pauses or resumes indexing cleanly between items. `resume` replies with the indexing `state` that `status` reports once the queue it ran has ended or paused.

### `search`
Request: `{"cmd": "search", "query": "...", "kinds": ["image", "pdf", "document", "audio", "video"], "roots": [...], "limit": 50, "mode": "hybrid"|"fts"|"semantic"}`

- `mode="fts"` executes only SQLite FTS5 + exact filename lookup with zero encoder/GPU latency (for live typing in file managers such as Strata).
- `mode="hybrid"` (default) fuses FTS5 exact filename/passage matches with normalized `[0.0, 1.0]` multi-vector MaxSim / cosine vector similarity.
- Response: `{"mode": "...", "hits": [{"path", "kind", "score", "page", "box", "time_range", "snippet"}]}` where `score` is normalized to `[0.0, 1.0]` and `snippet` highlights matched terms with `<mark>...</mark>`.

### `vectors`
Request: `{"cmd": "vectors", "roots": ["/abs/dir"], "pool": "mean"|"max"}`

Response: `{"layout_space_id", "model_id", "dim", "vectors": {"/abs/img.png": [f32, ...]}}`.

### `embed_text`
Request: `{"cmd": "embed_text", "texts": ["..."], "pool": "mean"|"max"}`

Response: `{"layout_space_id", "model_id", "dim", "vectors": [[f32, ...], ...]}`.

### `embed_images`
Request:
```json
{"cmd": "embed_images", "paths": ["/abs/a.png"], "pool": "mean", "persist": false, "device": "auto"}
```
- `device`: `"auto" | "cpu" | "gpu"` (default `"auto"`).
- `persist`: when `false` (default), paths are NOT added to permanent indexed roots; vectors are cached in an ephemeral SQLite table keyed by `(file_sha256, layout_space_id)`.
- Response: `{"layout_space_id", "model_id", "dim", "device_used": "cpu"|"gpu", "vectors": {"/abs/a.png": [...]}, "errors": {"/abs/bad.png": "..."}}`.

### `score_texts`
Request: `{"cmd": "score_texts", "roots": ["/abs/dir"], "texts": ["indoor", "outdoor"]}`

Response: `{"layout_space_id", "model_id", "dim", "scoring_mode", "device_used": "cpu"|"gpu", "scores": {"/abs/img.png": [f32, ...]}, "errors": {"/abs/other.png": "..."}}` with every score finite and in `[0.0, 1.0]`. A path appears under `scores` or `errors`, never both.

### `score_texts_paths`
Request: `{"cmd": "score_texts_paths", "paths": ["/abs/a.png"], "texts": ["sharp", "blurry"], "device": "auto"}`

Response: `{"layout_space_id", "model_id", "dim", "scoring_mode", "device_used": "cpu"|"gpu", "scores": {"/abs/a.png": [f32, ...]}, "errors": {...}}` with every score finite and in `[0.0, 1.0]`. A path appears under `scores` or `errors`, never both.

### Text-axis scoring modes
One backend reports one `scoring_mode` in every `score_texts` and `score_texts_paths` reply, whatever paths or texts a request carries, so replies for one axis can be merged.

Both commands read the index off the event loop, so `hello`, `status` and other requests on other connections keep answering while a large axis is read.

- `"maxsim"` (OmniEVIE-4B): each file scores the gated MaxSim of its best multi-vector unit, the score `search` with `"mode": "semantic"` gives that unit, with clip segments scored against the video-target query. A file's order on the axis therefore follows semantic `search` over multi-vector units. A file that also has single-vector units (for example an audio track) may rank differently in `search`, where those units score by cosine. `pool` selects the layout space but does not change MaxSim scores.

  A file with no multi-vector record goes under `errors`; it is never scored by mean-vector cosine. `score_texts` scores the stored records of the files under `roots`. `score_texts_paths` scores a path indexed in the layout space by its stored records while the file still matches its index row (same size, and same mtime or SHA-256), so it scores as in `score_texts`. Any other image, ad hoc or changed since indexing, is encoded once with OCR, as `search_paths` with `persist` encodes it, and its records are cached by content in the v2 variant cache. Later calls read them, and indexing the file later gives the same records up to batch-composition drift. A first call therefore takes about as long as indexing its uncached images, and a call that wants an image another call is encoding waits for it. Other ad-hoc files (video, PDF, documents, audio) are not encoded: they go under `errors`. `device_used` is `"cpu"` when neither a prompt nor a file had to be encoded.
- `"cosine"`, `"cosine_mu_avg"` and other backend modes: the cosine of the prompt and each file's layout vector, mapped to `[0, 1]`. `score_texts_paths` encodes and caches ad-hoc paths for this mode.

### Framing Limits

Requests are capped at 16 MiB per NDJSON line (returning `frame_too_large` in a v1 error envelope if exceeded). Responses allow up to 256 MiB per line to accommodate full-catalog `vectors` and `score_texts` responses.

### GPU Coexistence Leases (`gpu_evict_if_idle`, `gpu_renew`, `gpu_release`)

All GPU-using RPCs automatically increment/decrement an internal `active_gpu_rpcs` refcount (no changes required from sibling clients like Strata). Before loading weights onto CUDA, the daemon checks live NVML driver-free VRAM (`driver_vram_free >= peak_vram + 2048 MiB`), routing automatically to CPU fallback if headroom is tight or while a `yield_block` lease is held.

- **`gpu_evict_if_idle`**:
  `{"cmd": "gpu_evict_if_idle", "client": "explorer", "wait_s": 5.0, "ttl_s": 30.0, "active_job": true}`
  Waits up to `wait_s` for `active_gpu_rpcs == 0`, atomically acquires a `yield_block` lease (`ttl_s <= 60`), unloads CUDA weights + empties cache, and returns:
  `{"lease_id": "..." | null, "gpu_resident": bool, "driver_vram_free_bytes": int | null, "blocking_rpcs": int}`.
- **`gpu_renew`**:
  `{"cmd": "gpu_renew", "lease_id": "...", "ttl_s": 30.0, "active_job": true}`
  Extends lease TTL. When `active_job` is `false`, cumulative idle hold is capped at `60 s`; active external GPU jobs may renew without livelocking long workflows.
- **`gpu_release`**:
  `{"cmd": "gpu_release", "lease_id": "..."}`
  Releases the lease immediately.
