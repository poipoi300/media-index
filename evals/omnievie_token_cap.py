"""OmniEVIE-4B image-token cap, 1,024 vs 4,096 tokens per image (``media-index#66``).

The cap is ``max_image_tokens`` on ``OmniEVIE4BBackend``: the processor resizes each still
image to at most ``cap * 32 * 32`` pixels (text and video are unaffected). The checkpoint's own
``processor_config.json`` gives ~1,024 tokens; ``omnievie 1.0.0`` overrides it with 4,096.

Subcommands (GPU ones run under the shared GPU lock, e.g. ``flock <lock> python ...``):

- ``grids`` (CPU): visual tokens per image at both caps from the processor's resize rule, for an
  indexed image catalog and the public bakeoff dataset; checked against the real processor.
- ``encode`` (GPU, takes the lock itself per chunk): multi-vector records for every catalog
  image at one cap, checkpointed on a time budget.
- ``bench`` (GPU): end-to-end encode cost per cap on pre-decoded catalog images and pages
  (processor resize + forward + Ward ST-HAC + int8 packing), ABBA, Mann-Whitney permutation test.
- ``pages`` (GPU): ViDoRe V3 page retrieval over every English query, from two bakeoff run dirs'
  page records (``run_bakeoff.py --models omnievie-4b omnievie-4b-tok1024``).
- ``neighbours`` (GPU): catalog neighbour change and creator-folder precision per cap.
- ``axis`` (GPU): text-axis scores per cap, plus blind contact sheets for a judge.
- ``judged`` (CPU): precision of the judged axis picks per cap.
- ``report`` (CPU): the publishable aggregates, ``evals/results/omnievie_token_cap_v1.json``.

Private outputs (paths, folder names, axis texts, pictures) stay in ``--out`` under the eval
cache; ``report`` copies only aggregates. The ``v1`` run, with
``R=~/.cache/media-index/evals/runs``, ``C="--db <index.db> --root <catalog root/>"`` and
``L=<gpu.lock>``::

    python evals/omnievie_token_cap.py grids $C --dataset <public-bakeoff-v1/dataset.json> \\
        --out $R/token-cap-66
    python evals/omnievie_token_cap.py encode $C --lock $L --max-image-tokens 1024 --out <1024 dir>
    # pages: copy reps-{image,video,text}.npz of public-bakeoff-v1/omnievie-4b into both model
    # dirs (the cap does not touch them), then encode the pages at both caps:
    python evals/run_bakeoff.py --dataset <dataset.json> --run-dir $R/token-cap-66-public \\
        --models omnievie-4b-tok1024 omnievie-4b
    flock $L python evals/omnievie_token_cap.py bench $C --dataset <dataset.json> \\
        --out $R/token-cap-66/bench
    flock $L python evals/omnievie_token_cap.py pages --run-dir $R/token-cap-66-public \\
        --vidore-root <evals/public> --out $R/token-cap-66
    flock $L python evals/omnievie_token_cap.py neighbours $C --runs <4096 dir> <1024 dir> \\
        --split-folder <mixed folder> --exclude-anchor-folder <misc folder> \\
        --bench-dir $R/token-cap-66/bench --out $R/token-cap-66
    flock $L python evals/omnievie_token_cap.py axis $C --runs <4096 dir> <1024 dir> \\
        --axes <private axes.txt> --out $R/token-cap-66/axis
    # a blind judge writes judgments.json from the axis_*.png sheets alone, then:
    python evals/omnievie_token_cap.py judged --out $R/token-cap-66/axis --judgments <json>
    python evals/omnievie_token_cap.py report --out $R/token-cap-66 \\
        --public-run-dir $R/token-cap-66-public --results evals/results/omnievie_token_cap_v1.json
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import math
import os
import random
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CAPS = (4096, 1024)
QWEN_SPACE = "Qwen/Qwen3-VL-Embedding-2B:single_vector:v2:mean"
MODEL_ID = "tencent/OmniEVIE-4B"
PATCH_FACTOR = 32  # 16 px patches, 2x2 merge: one visual token per 32x32 px
MIN_PIXELS = 65536  # Qwen2VLImageProcessor size["shortest_edge"] in the OmniEVIE checkpoint
CHECKPOINT_S = 120.0
MIN_EFFECT = 0.20
VIDORE_DOMAINS = ("vidore_v3_computer_science", "vidore_v3_hr")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str), "utf-8")
    os.replace(tmp, path)


# --------------------------------------------------------------------------- catalog


def catalog(db: Path, root: str) -> tuple[list[str], np.ndarray]:
    """Indexed images under ``root`` (sorted by path) and their Qwen3-VL-2B file vectors."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT v.path, v.dim, v.vector_blob FROM file_vectors v JOIN files f USING(path) "
        "WHERE v.layout_space_id = ? AND f.kind = 'image' AND substr(f.path, 1, ?) = ? "
        "ORDER BY v.path",
        (QWEN_SPACE, len(root), root),
    ).fetchall()
    con.close()
    paths, vecs = [], []
    for path, dim, blob in rows:
        v = np.frombuffer(blob, dtype="<f4")
        if v.shape[0] != dim:
            raise ValueError(f"{path}: blob holds {v.shape[0]} floats, dim says {dim}")
        paths.append(path)
        vecs.append(v)
    return paths, np.stack(vecs).astype(np.float32)


def catalog_sizes(db: Path, root: str) -> dict[str, tuple[int, int]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT path, width, height FROM files WHERE kind = 'image' AND substr(path, 1, ?) = ?",
        (len(root), root),
    ).fetchall()
    con.close()
    return {p: (int(w), int(h)) for p, w, h in rows if w and h}


def decode_like_v1(path: str) -> Any:
    """The decode the 4,096-token Netpad run used (no EXIF transpose); identical for both caps."""
    from PIL import Image

    from media_index.transformers_backend import composite_to_rgb

    with Image.open(io.BytesIO(Path(path).read_bytes())) as img:
        return composite_to_rgb(img)


def load_records(path: Path) -> dict[str, bytes]:
    if not path.exists():
        return {}
    with np.load(path) as z:
        ids, blobs, off = z["ids"], z["blobs"], z["offsets"]
    return {str(i): blobs[off[k] : off[k + 1]].tobytes() for k, i in enumerate(ids)}


def save_records(path: Path, done: dict[str, bytes], errors: dict[str, str] | None = None) -> None:
    """Atomic ``.npz`` of record blobs; ``errors`` (encode runs only) go to ``errors.json``."""
    ids = list(done)
    raw = [np.frombuffer(done[i], dtype=np.uint8) for i in ids]
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        ids=np.asarray(ids, dtype=np.str_),
        blobs=np.concatenate(raw) if raw else np.zeros(0, np.uint8),
        offsets=np.cumsum([0] + [r.shape[0] for r in raw]),
    )
    os.replace(tmp, path)
    if errors is not None:
        write_json(path.with_name("errors.json"), errors)


@contextmanager
def gpu_lock(lock: Path) -> Iterator[None]:
    with open(lock, "a") as fh:
        log("waiting for GPU lock")
        fcntl.flock(fh, fcntl.LOCK_EX)
        log("GPU lock held")
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
            log("GPU lock released")


# --------------------------------------------------------------------------- grids


def visual_tokens(width: int, height: int, cap: int) -> int:
    """Visual tokens the OmniEVIE processor produces for a ``width x height`` image.

    ``transformers``' Qwen2-VL ``smart_resize`` (factor 32, the checkpoint's minimum pixels, the
    cap as maximum pixels), ported so this needs no model packages; ``grids`` checks it against
    the real processor.
    """
    max_pixels = cap * PATCH_FACTOR * PATCH_FACTOR
    h = round(height / PATCH_FACTOR) * PATCH_FACTOR
    w = round(width / PATCH_FACTOR) * PATCH_FACTOR
    if h * w > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h = max(PATCH_FACTOR, math.floor(height / beta / PATCH_FACTOR) * PATCH_FACTOR)
        w = max(PATCH_FACTOR, math.floor(width / beta / PATCH_FACTOR) * PATCH_FACTOR)
    elif h * w < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / (height * width))
        h = math.ceil(height * beta / PATCH_FACTOR) * PATCH_FACTOR
        w = math.ceil(width * beta / PATCH_FACTOR) * PATCH_FACTOR
    return (h // PATCH_FACTOR) * (w // PATCH_FACTOR)


def processor_tokens(images: Sequence[Any], cap: int) -> list[int]:
    from omnievie.processing import OmniEVIEProcessor  # type: ignore[import-not-found]

    ip = OmniEVIEProcessor(MODEL_ID, max_image_tokens=cap).processor.image_processor
    out = []
    for img in images:
        t, gh, gw = ip(images=[img], return_tensors="pt")["image_grid_thw"][0].tolist()
        out.append(int(t * (gh // 2) * (gw // 2)))
    return out


def token_summary(sizes: Sequence[tuple[int, int]]) -> dict[str, Any]:
    tok = {cap: np.array([visual_tokens(w, h, cap) for w, h in sizes]) for cap in CAPS}
    same = tok[4096] == tok[1024]
    return {
        "images": len(sizes),
        "unaffected": int(same.sum()),
        "affected": int((~same).sum()),
        "tokens_total": {str(c): int(tok[c].sum()) for c in CAPS},
        "tokens_p5_p50_p95": {
            str(c): [int(np.percentile(tok[c], q)) for q in (5, 50, 95)] for c in CAPS
        },
    }


def cmd_grids(args: argparse.Namespace) -> None:
    from PIL import Image

    sizes = catalog_sizes(args.db, args.root)
    paths, _ = catalog(args.db, args.root)
    missing = [p for p in paths if p not in sizes]
    report: dict[str, Any] = {
        "catalog": token_summary([sizes[p] for p in paths if p in sizes]),
        "catalog_missing_size": len(missing),
    }
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    for kind in ("image", "page"):
        dims = []
        for it in dataset["items"]:
            if it["kind"] == kind:
                with Image.open(it["path"]) as img:
                    dims.append(img.size)
        report[f"public_{kind}"] = token_summary(dims)
    # The resize rule above against the real processor, on random catalog images and pages.
    rng = random.Random(args.seed)
    check = rng.sample(paths, 12) + [
        it["path"] for it in rng.sample([i for i in dataset["items"] if i["kind"] == "page"], 8)
    ]
    imgs = [decode_like_v1(p) for p in check]
    mismatches = 0
    for cap in CAPS:
        real = processor_tokens(imgs, cap)
        rule = [visual_tokens(im.width, im.height, cap) for im in imgs]
        mismatches += sum(a != b for a, b in zip(real, rule, strict=True))
    report["rule_vs_processor"] = {
        "images": len(imgs),
        "caps": list(CAPS),
        "mismatches": mismatches,
    }
    write_json(args.out / "grids.json", report)
    log(json.dumps(report, indent=1))


# --------------------------------------------------------------------------- encode


def cmd_encode(args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from media_index.omnievie_backend import OmniEVIE4BBackend

    paths, _ = catalog(args.db, args.root)
    ckpt = args.out / "omnievie_records.npz"
    done = load_records(ckpt)
    err_path = args.out / "errors.json"
    errors: dict[str, str] = json.loads(err_path.read_text()) if err_path.exists() else {}
    todo = [p for p in paths if p not in done and p not in errors]
    log(f"{len(paths)} images, {len(done)} done, {len(errors)} failed, {len(todo)} to go")

    def decode(p: str) -> tuple[str, Any, str | None]:
        try:
            return p, decode_like_v1(p), None
        except Exception as exc:  # counted per file, never dropped
            return p, None, f"{type(exc).__name__}: {exc}"

    pool = ThreadPoolExecutor(3)  # decodes the next batch while the GPU runs this one
    while todo:
        with gpu_lock(args.lock):
            backend = OmniEVIE4BBackend(max_image_tokens=args.max_image_tokens)
            chunk_start = last_save = time.monotonic()
            n0 = len(done)
            pending = pool.map(decode, todo[: args.batch])
            while todo and time.monotonic() - chunk_start < args.chunk_s:
                todo = todo[args.batch :]
                decoded = list(pending)
                if todo:  # decode the next batch while this one runs on the GPU
                    pending = pool.map(decode, todo[: args.batch])
                images, keys = [], []
                for p, img, err in decoded:
                    if err is not None:
                        errors[p] = err
                    else:
                        images.append(img)
                        keys.append(p)
                if images:
                    recs = backend.encode_images_multi_vector(images, device="gpu")
                    for key, rec in zip(keys, recs, strict=True):
                        done[key] = rec.to_bytes()
                if time.monotonic() - last_save > CHECKPOINT_S:
                    save_records(ckpt, done, errors)
                    last_save = time.monotonic()
                    rate = (len(done) - n0) / (time.monotonic() - chunk_start)
                    log(f"{len(done)}/{len(paths)} ({rate:.2f} img/s), {len(errors)} failed")
            save_records(ckpt, done, errors)
            backend.unload_gpu()
            del backend
        log(f"chunk done: {len(done)}/{len(paths)}")
        if todo:
            time.sleep(5)  # let a queued sibling take the lock
    pool.shutdown()
    meta = {
        "model": MODEL_ID,
        "max_image_tokens": args.max_image_tokens,
        "images": len(paths),
        "encoded": len(done),
        "errors": len(errors),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json(args.out / "encode_meta.json", meta)
    log(f"encode finished: {meta}")


# --------------------------------------------------------------------------- bench


def foreign_gpu_mib() -> int:
    """GPU memory held by processes other than this one (contention evidence)."""
    from omnievie_page_vram import parse_nvidia_smi_compute_apps  # type: ignore[import-not-found]

    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return sum(parse_nvidia_smi_compute_apps(out, my_pid=os.getpid())[1].values())


def consecutive_runs(n: int, runs: int, length: int, rng: random.Random) -> list[int]:
    """``runs`` non-overlapping runs of ``length`` consecutive indices out of ``range(n)``.

    Consecutive files in path order are what the indexer batches together (same-size images
    share a forward pass), so the cost sample keeps production's batching.
    """
    if runs * length > n:
        raise ValueError(f"{runs} runs of {length} do not fit in {n} items")
    starts: list[int] = []
    while len(starts) < runs:
        s = rng.randrange(0, n - length + 1)
        if all(abs(s - t) >= length for t in starts):
            starts.append(s)
    return [s + i for s in sorted(starts) for i in range(length)]


def mwu(a: Sequence[float], b: Sequence[float]) -> float:
    import scipy.stats as st  # type: ignore[import-untyped]

    return float(st.mannwhitneyu(a, b, method=st.PermutationMethod()).pvalue)


def cmd_bench(args: argparse.Namespace) -> None:
    import torch  # type: ignore[import-not-found]
    from omnievie import pooling  # type: ignore[import-not-found]
    from omnievie.processing import OmniEVIEProcessor

    from media_index.multivector import record_from_unit_vectors
    from media_index.omnievie_backend import OmniEVIE4BBackend
    from media_index.transformers_backend import composite_to_rgb

    rng = random.Random(args.seed)
    paths, _ = catalog(args.db, args.root)
    sample = [paths[i] for i in consecutive_runs(len(paths), 4, 16, rng)]
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    pages = [it for it in dataset["items"] if it["kind"] == "page"]
    page_sample = [pages[i]["path"] for i in consecutive_runs(len(pages), 2, 12, rng)]
    work = {
        "catalog": [decode_like_v1(p) for p in sample],
        "page": [decode_like_v1(p) for p in page_sample],
    }
    log(f"decoded {len(work['catalog'])} catalog images and {len(work['page'])} pages")

    # Both caps share one loaded model so the passes can alternate (ABBA) without reloading:
    # each pass swaps the processor (the only cap-dependent part) and the backend's cap, which
    # sets the batch limit. ``neighbours`` checks the swap against a fresh 1,024 load
    # (``processor_swap_check_1024``). Stage timers wrap the instance's methods.
    backend = OmniEVIE4BBackend(max_image_tokens=4096)
    model = backend._ensure_loaded("gpu")
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    procs = {4096: model.processor, 1024: OmniEVIEProcessor(MODEL_ID, max_image_tokens=1024)}
    stage: dict[str, float] = {}

    def timed(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*a: Any, **k: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                stage[name] = stage.get(name, 0.0) + time.perf_counter() - t0

        return wrapper

    run_fn = model._run
    model._run = timed("forward_s", run_fn)  # returns CPU tensors: synchronizes
    for proc in procs.values():
        proc.document_images = timed("preprocess_s", proc.document_images)

    def encode(images: list[Any], cap: int) -> tuple[list[Any], dict[str, float]]:
        """``OmniEVIE4BBackend.encode_images_multi_vector`` with stage timers."""
        model.processor = procs[cap]
        backend._max_image_tokens = cap
        stage.clear()
        ward_wall = ward_cpu = 0.0
        t0, c0 = time.perf_counter(), time.thread_time()
        rgb = [composite_to_rgb(img) for img in images]
        recs = []
        for tokens, grid in backend._image_token_batches(rgb, device="gpu"):
            w0, wc = time.perf_counter(), time.thread_time()
            pooled = pooling.image(tokens, grid)
            ward_wall += time.perf_counter() - w0
            ward_cpu += time.thread_time() - wc
            recs.append(record_from_unit_vectors(pooled.numpy()))
        torch.cuda.synchronize()
        out = {
            "total_s": time.perf_counter() - t0,
            "thread_cpu_s": time.thread_time() - c0,
            "ward_s": ward_wall,
            "ward_thread_cpu_s": ward_cpu,
            **stage,
        }
        return recs, out

    def batch_limits(images: list[Any], cap: int) -> list[int]:
        backend._max_image_tokens = cap
        return sorted({backend._image_batch_limit(im.width, im.height) for im in images})

    order = [4096, 1024] * args.warmup
    abba = [4096, 1024, 1024, 4096]
    order += [abba[i % 4] for i in range(2 * args.runs)]
    report: dict[str, Any] = {
        "runs_per_side": args.runs,
        "warmup_per_side": args.warmup,
        "min_effect": MIN_EFFECT,
        "torch_threads": torch.get_num_threads(),
        "nproc": os.cpu_count(),
        "resident_vram_mib": round(resident / 2**20, 1),
        "workloads": {},
    }
    records: dict[str, dict[int, list[bytes]]] = {}
    for kind, images in work.items():
        passes: dict[int, list[dict[str, float]]] = {c: [] for c in CAPS}
        errors = 0
        for i, cap in enumerate(order):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            load0, foreign0 = os.getloadavg()[0], foreign_gpu_mib()
            try:
                recs, t = encode(images, cap)
            except Exception as exc:  # counted; the pass is excluded from the timings
                errors += 1
                log(f"{kind} cap {cap} pass {i} failed: {type(exc).__name__}: {exc}")
                continue
            if len(recs) != len(images):
                errors += 1
                continue
            t["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            t["load_avg_1m"] = max(load0, os.getloadavg()[0])
            t["foreign_gpu_mib"] = max(foreign0, foreign_gpu_mib())
            records.setdefault(kind, {})[cap] = [r.to_bytes() for r in recs]
            if i >= 2 * args.warmup:
                passes[cap].append(t)
            log(f"{kind} cap {cap}: {json.dumps({k: round(v, 2) for k, v in t.items()})}")
        n = len(images)
        tot = {c: [p["total_s"] for p in passes[c]] for c in CAPS}
        p_value = mwu(tot[4096], tot[1024])
        gap = 1.0 - float(np.median(tot[1024]) / np.median(tot[4096]))
        if p_value < 0.05 and abs(gap) >= MIN_EFFECT:
            verdict = "1024 faster" if gap > 0 else "1024 slower"
        elif p_value < 0.05:
            verdict = f"difference below {MIN_EFFECT:.0%}"
        else:
            verdict = "no measurable difference"
        tokens = {c: [visual_tokens(im.width, im.height, c) for im in images] for c in CAPS}
        report["workloads"][kind] = {
            "items": n,
            "visual_tokens_total": {str(c): int(sum(tokens[c])) for c in CAPS},
            "batch_limits": {str(c): batch_limits(images, c) for c in CAPS},
            "passes": {str(c): passes[c] for c in CAPS},
            "files_per_s_median": {str(c): n / float(np.median(tot[c])) for c in CAPS},
            "files_per_s_range": {str(c): [n / max(tot[c]), n / min(tot[c])] for c in CAPS},
            "stage_median_s": {
                str(c): {
                    k: float(np.median([p.get(k, 0.0) for p in passes[c]]))
                    for k in ("preprocess_s", "forward_s", "ward_s", "ward_thread_cpu_s", "total_s")
                }
                for c in CAPS
            },
            "peak_vram_mib_max": {str(c): max(p["peak_vram_mib"] for p in passes[c]) for c in CAPS},
            "median_time_saved": gap,
            "p_value": p_value,
            "verdict": verdict,
            "errors": errors,
        }
        log(f"{kind}: {report['workloads'][kind]['files_per_s_median']} {verdict} p={p_value:.4f}")
    report["load_average_end"] = os.getloadavg()
    write_json(args.out / "bench.json", report)
    # Records of the last pass per cap, to check the processor swap and the 4096 noise floor.
    for kind, by_cap in records.items():
        keys = sample if kind == "catalog" else page_sample
        for cap, blobs in by_cap.items():
            save_records(args.out / f"bench_{kind}_{cap}.npz", dict(zip(keys, blobs, strict=True)))


# --------------------------------------------------------------------------- shared scoring


def record_arrays(blobs: Sequence[bytes]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mu_avg (N, 64), padded dequantized centroids (N, 128, 64), valid mask (N, 128)."""
    from media_index.multivector import MultiVectorRecord

    recs = [MultiVectorRecord.from_bytes(b, dim=64) for b in blobs]
    mu = np.stack([r.mean_f32 for r in recs]).astype(np.float32)
    cents = np.zeros((len(recs), 128, 64), dtype=np.float32)
    valid = np.zeros((len(recs), 128), dtype=bool)
    for i, r in enumerate(recs):
        c = r.dequantized_centroids()
        cents[i, : c.shape[0]] = c
        valid[i, : c.shape[0]] = True
    return mu, cents, valid


def symmetric_maxsim(
    anchor: Any, anchor_valid: Any, cents: Any, valid: Any, chunk: int = 2048
) -> np.ndarray:
    """Symmetric mean MaxSim of one record against all (the Netpad v1 image-to-image score)."""
    import torch

    out = []
    a = anchor[anchor_valid]  # (ka, 64)
    for s in range(0, cents.shape[0], chunk):
        c, v = cents[s : s + chunk], valid[s : s + chunk]
        sim = torch.einsum("ad,nkd->nak", a, c)  # (n, ka, k)
        a2d = sim.masked_fill(~v[:, None, :], float("-inf")).amax(2).mean(1)
        d2a = sim.amax(1).masked_fill(~v, 0.0).sum(1) / v.sum(1)
        out.append((0.5 * (a2d + d2a)).cpu().numpy())
    return np.concatenate(out)


def gated_maxsim(query: Any, cents: Any, valid: Any, chunk: int = 4096) -> np.ndarray:
    """Official gated noise-floor MaxSim of one encoded query against all records (fp32, as
    ``gated_noise_floor_maxsim`` and the bakeoff's ``OmniEVIEEncoder.score`` compute it)."""
    import torch

    from media_index.multivector import OMNIEVIE_NOISE_BETA, OMNIEVIE_NOISE_THETA

    u = torch.nn.functional.normalize(torch.from_numpy(query.vectors).to(cents.device), dim=-1)
    w = torch.from_numpy(query.weights).to(cents.device)
    out = []
    for s in range(0, cents.shape[0], chunk):
        sim = torch.einsum("lh,nkh->nlk", u, cents[s : s + chunk])
        best = sim.masked_fill(~valid[s : s + chunk, None, :], float("-inf")).amax(2)
        boosted = best + OMNIEVIE_NOISE_BETA * torch.relu(best - OMNIEVIE_NOISE_THETA)
        out.append((boosted * w[None, :]).sum(1).cpu().numpy())
    return np.concatenate(out)


def topk_rows(scores: np.ndarray, k: int, exclude: int | None = None) -> np.ndarray:
    """The ``k`` best indices, ties broken by the lower index (a stable full sort)."""
    s = scores.astype(np.float64, copy=True)
    if exclude is not None:
        s[exclude] = -np.inf
    return np.argsort(-s, kind="stable")[:k]


def bootstrap_mean_ci(
    values: np.ndarray, clusters: np.ndarray | None = None, *, n_boot: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """95% percentile CI of the mean, resampling clusters (or rows) with replacement."""
    if len(values) == 0:
        nan = float("nan")
        return {"mean": nan, "ci_low": nan, "ci_high": nan, "clusters": 0, "n": 0}
    rng = np.random.default_rng(seed)
    if clusters is None:
        clusters = np.arange(len(values))
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(uniq))
    counts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "clusters": len(uniq),
        "n": len(values),
    }


# --------------------------------------------------------------------------- pages


def ndcg_at_10(order: Sequence[str], gains: dict[str, int]) -> float:
    dcg = sum(gains.get(u, 0) / np.log2(r + 2) for r, u in enumerate(order[:10]))
    ideal = sorted(gains.values(), reverse=True)[:10]
    idcg = sum(g / np.log2(r + 2) for r, g in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def vidore_queries(root: Path) -> list[dict[str, Any]]:
    import polars as pl  # type: ignore[import-not-found]

    out = []
    for domain in VIDORE_DOMAINS:
        src = root / domain
        queries = pl.read_parquet(src / "queries" / "*.parquet").filter(
            pl.col("language") == "english"
        )
        qrels = pl.read_parquet(src / "qrels" / "*.parquet").with_columns(
            pl.col("query_id").cast(pl.Utf8),
            pl.col("corpus_id").cast(pl.Utf8),
            pl.col("score").cast(pl.Int32),
        )
        rel: dict[str, dict[str, int]] = {}
        for row in qrels.filter(pl.col("score") > 0).iter_rows(named=True):
            rel.setdefault(row["query_id"], {})[f"page:{domain}:{row['corpus_id']}"] = row["score"]
        for q in queries.iter_rows(named=True):
            gains = rel.get(str(q["query_id"]))
            if gains:
                out.append(
                    {"query_id": f"{domain}:{q['query_id']}", "query": q["query"], "gains": gains}
                )
    return out


def cmd_pages(args: argparse.Namespace) -> None:
    from bakeoff_encoders import OmniEVIEEncoder  # type: ignore[import-not-found]
    from run_bakeoff import load_reps  # type: ignore[import-not-found]

    queries = vidore_queries(args.vidore_root)
    sides = {
        name: load_reps(args.run_dir / name / "reps-page.npz", single_vector=False)
        for name in args.models
    }
    ids = sorted(next(iter(sides.values())))
    for name, reps in sides.items():
        if sorted(reps) != ids:
            raise ValueError(f"{name}: page records differ from {args.models[0]}")
    for q in queries:
        missing = set(q["gains"]) - set(ids)
        if missing:
            raise ValueError(
                f"{q['query_id']}: relevant pages not in the corpus: {sorted(missing)[:3]}"
            )
    log(f"{len(queries)} English ViDoRe V3 queries over {len(ids)} pages")

    # Queries do not depend on the image cap: encode them once, then rank each side's pages with
    # the bakeoff's own fp32 scorer (general-target query, as for every non-video item).
    enc = OmniEVIEEncoder()
    enc.load()
    encoded = [enc.backend.encode_query_with_weights(q["query"], target="general") for q in queries]
    kinds = dict.fromkeys(ids, "page")
    per_query: dict[str, dict[str, list[float]]] = {}
    for name, reps in sides.items():
        rows: dict[str, list[float]] = {"ndcg10": [], "rr": [], "r10": []}
        for q, e in zip(queries, encoded, strict=True):
            scores = enc.score((e,), reps, kinds, video_query_for_video=False)
            order = sorted(scores, key=lambda u: (-scores[u], u))
            first = next(r for r, u in enumerate(order, 1) if u in q["gains"])
            rows["ndcg10"].append(ndcg_at_10(order, q["gains"]))
            rows["rr"].append(1.0 / first)
            rows["r10"].append(float(first <= 10))
        per_query[name] = rows
    enc.unload()
    a, b = args.models
    report: dict[str, Any] = {"queries": len(queries), "pages": len(ids), "metrics": {}}
    for m in ("ndcg10", "rr", "r10"):
        diff = np.array(per_query[b][m]) - np.array(per_query[a][m])
        report["metrics"][m] = {
            a: float(np.mean(per_query[a][m])),
            b: float(np.mean(per_query[b][m])),
            f"{b} - {a}": bootstrap_mean_ci(diff, seed=args.seed),
            "queries_better": int((diff > 0).sum()),
            "queries_worse": int((diff < 0).sum()),
        }
    write_json(args.out / "pages.json", report)
    log(json.dumps(report, indent=1))


# --------------------------------------------------------------------------- neighbours


def creator_labels(
    paths: Sequence[str], root: str, split: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Creator label (top-level folder, or the subfolder for ``split`` folders) and leaf dir."""
    labels, leaves = [], []
    for p in paths:
        parts = p[len(root) :].split("/")
        top = parts[0] if len(parts) > 1 else "(root)"
        labels.append(f"{top}/{parts[1]}" if top in split and len(parts) > 2 else top)
        leaves.append("/".join(parts[:-1]))
    return np.array(labels), np.array(leaves)


def cmd_neighbours(args: argparse.Namespace) -> None:
    import torch

    paths, qwen = catalog(args.db, args.root)
    recs = {
        cap: load_records(d / "omnievie_records.npz")
        for cap, d in zip(CAPS, args.runs, strict=True)
    }
    keep = [p for p in paths if all(p in r for r in recs.values())]
    idx = {p: i for i, p in enumerate(paths)}
    qwen = qwen[[idx[p] for p in keep]]
    paths = keep
    n = len(paths)
    labels, leaves = creator_labels(paths, args.root, args.split_folder)
    anchor_ok = ~np.isin(labels, args.exclude_anchor_folder)
    arrays = {cap: record_arrays([recs[cap][p] for p in paths]) for cap in CAPS}
    log(f"{n} images in both runs; {int(anchor_ok.sum())} anchors")

    k, deep = 10, 60
    q_top = np.zeros((n, deep), dtype=np.int64)
    top = {cap: np.zeros((n, deep), dtype=np.int64) for cap in CAPS}
    for s in range(0, n, 512):
        rows = np.arange(s, min(n, s + 512))
        for mat, dest in [(qwen, q_top)] + [(arrays[c][0], top[c]) for c in CAPS]:
            sims = mat[rows] @ mat.T
            sims[np.arange(len(rows)), rows] = -np.inf
            # A stable full sort: exact ties (duplicate files) go to the lower index.
            dest[rows] = np.argsort(-sims, axis=1, kind="stable")[:, :deep]

    def precision(nb: np.ndarray) -> np.ndarray:
        return np.asarray((labels[nb[:, :k]] == labels[:, None]).mean(1), dtype=np.float64)

    def dedup_precision(nb: np.ndarray) -> np.ndarray:
        """Precision over the first 10 neighbours that are not Qwen near-duplicates (cos >= .95)."""
        out = np.full(n, np.nan)
        for i in range(n):
            cos = qwen[nb[i]] @ qwen[i]
            kept = nb[i][cos < 0.95][:k]
            if len(kept) == k:
                out[i] = float((labels[kept] == labels[i]).mean())
        return out

    a_idx = np.flatnonzero(anchor_ok)
    clusters = leaves[a_idx]
    report: dict[str, Any] = {
        "images": n,
        "anchors": len(a_idx),
        "creator_labels": len(set(labels.tolist())),
        "leaf_dirs": len(set(clusters.tolist())),
        "k": k,
    }
    prec = {c: precision(top[c]) for c in CAPS}
    report["creator_precision_at_10_mu_avg"] = {
        **{str(c): float(prec[c][a_idx].mean()) for c in CAPS},
        "qwen3_vl_2b": float(precision(q_top)[a_idx].mean()),
        "1024 - 4096": bootstrap_mean_ci(
            prec[1024][a_idx] - prec[4096][a_idx], clusters, seed=args.seed
        ),
    }
    dd = {c: dedup_precision(top[c]) for c in CAPS}
    ok = a_idx[~np.isnan(dd[1024][a_idx]) & ~np.isnan(dd[4096][a_idx])]
    report["creator_precision_at_10_mu_avg_no_near_dups"] = {
        **{str(c): float(dd[c][ok].mean()) for c in CAPS},
        "anchors": len(ok),
        "1024 - 4096": bootstrap_mean_ci(dd[1024][ok] - dd[4096][ok], leaves[ok], seed=args.seed),
    }
    ov = np.array([len(set(top[4096][i, :k]) & set(top[1024][i, :k])) for i in range(n)])
    report["overlap_at_10_between_caps_mu_avg"] = {
        "mean": float(ov.mean()),
        "p10_p50_p90": [float(np.percentile(ov, q)) for q in (10, 50, 90)],
    }
    report["overlap_at_10_with_qwen_mu_avg"] = {
        str(c): float(np.mean([len(set(top[c][i, :k]) & set(q_top[i, :k])) for i in range(n)]))
        for c in CAPS
    }
    mu_cos = (arrays[4096][0] * arrays[1024][0]).sum(1)
    report["mu_avg_cosine_between_caps"] = {
        "mean": float(mu_cos.mean()),
        "p1_p50_p99": [float(np.percentile(mu_cos, q)) for q in (1, 50, 99)],
    }
    sizes = catalog_sizes(args.db, args.root)
    tokens_same = np.array(
        [visual_tokens(*sizes[p], 4096) == visual_tokens(*sizes[p], 1024) for p in paths]
    )
    report["mu_avg_cosine_between_caps"]["unaffected_images_mean"] = (
        float(mu_cos[tokens_same].mean()) if tokens_same.any() else None
    )
    report["mu_avg_cosine_between_caps"]["affected_images_mean"] = float(
        mu_cos[~tokens_same].mean()
    )

    # 4096 at HEAD vs the old 4096 records on the bench sample: the run-to-run noise floor.
    if args.bench_dir is not None:
        fresh = load_records(args.bench_dir / "bench_catalog_4096.npz")
        fresh_1024 = load_records(args.bench_dir / "bench_catalog_1024.npz")
        sel = [idx2 for idx2, p in enumerate(paths) if p in fresh]
        f_mu = record_arrays([fresh[paths[i]] for i in sel])[0]
        f1_mu = record_arrays([fresh_1024[paths[i]] for i in sel])[0]
        floor_cos = (f_mu * arrays[4096][0][sel]).sum(1)
        swap_cos = (f1_mu * arrays[1024][0][sel]).sum(1)
        floor_ov = []
        base = arrays[4096][0]
        for j, i in enumerate(sel):
            s = base @ f_mu[j]
            s[i] = -np.inf
            floor_ov.append(len(set(topk_rows(s, k).tolist()) & set(top[4096][i, :k].tolist())))
        report["noise_floor_4096_rerun"] = {
            "images": len(sel),
            "mu_avg_cosine_mean": float(floor_cos.mean()),
            "mu_avg_cosine_min": float(floor_cos.min()),
            "overlap_at_10_mean": float(np.mean(floor_ov)),
            "between_caps_on_same_images_mu_cosine_mean": float(mu_cos[sel].mean()),
            "between_caps_on_same_images_overlap_at_10_mean": float(ov[sel].mean()),
        }
        report["processor_swap_check_1024"] = {
            "images": len(sel),
            "mu_avg_cosine_vs_fresh_load_mean": float(swap_cos.mean()),
            "mu_avg_cosine_vs_fresh_load_min": float(swap_cos.min()),
        }

    # Symmetric MaxSim neighbours (Netpad v1's multi-vector image-to-image score) on a sample.
    rng = np.random.default_rng(args.seed)
    ms_anchors = np.sort(
        rng.choice(a_idx, size=min(args.maxsim_anchors, len(a_idx)), replace=False)
    )
    ms_top: dict[int, np.ndarray] = {}
    for cap in CAPS:
        _, cents, valid = arrays[cap]
        c, v = torch.from_numpy(cents).cuda(), torch.from_numpy(valid).cuda()
        ms_top[cap] = np.stack(
            [topk_rows(symmetric_maxsim(c[i], v[i], c, v), k, exclude=int(i)) for i in ms_anchors]
        )
        del c, v
        torch.cuda.empty_cache()
    ms_prec = {c: (labels[ms_top[c]] == labels[ms_anchors][:, None]).mean(1) for c in CAPS}
    report["maxsim_sample"] = {
        "anchors": len(ms_anchors),
        "creator_precision_at_10": {str(c): float(ms_prec[c].mean()) for c in CAPS},
        "1024 - 4096": bootstrap_mean_ci(
            ms_prec[1024] - ms_prec[4096], leaves[ms_anchors], seed=args.seed
        ),
        "overlap_at_10_between_caps": float(
            np.mean(
                [len(set(ms_top[4096][j]) & set(ms_top[1024][j])) for j in range(len(ms_anchors))]
            )
        ),
    }
    write_json(args.out / "neighbours.json", report)
    log(json.dumps(report, indent=1))


# --------------------------------------------------------------------------- axis


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation with tied scores sharing their mean rank."""
    import scipy.stats as st

    return float(st.spearmanr(a, b).statistic)


def contact_sheet(items: list[tuple[int, str]], title: str, out: Path, size: int = 170) -> None:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    cols = 8
    rows = -(-len(items) // cols)
    cap_h, pad, head = 22, 6, 40
    canvas = Image.new(
        "RGB", (cols * (size + pad) + pad, head + rows * (size + cap_h + pad)), (245, 245, 245)
    )
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    draw.text((pad, 10), title, fill=(10, 10, 10), font=font)
    for n, (num, path) in enumerate(items):
        x = pad + (n % cols) * (size + pad)
        y = head + (n // cols) * (size + cap_h + pad)
        try:
            with Image.open(path) as src:
                src.draft("RGB", (size * 2, size * 2))
                thumb = ImageOps.exif_transpose(src).convert("RGB")
            thumb.thumbnail((size, size))
        except Exception:  # an unreadable file shows as a red tile, never silently dropped
            thumb = Image.new("RGB", (size, size), (90, 0, 0))
        canvas.paste(thumb, (x + (size - thumb.width) // 2, y + (size - thumb.height) // 2))
        draw.text((x + 2, y + size + 2), f"#{num}", fill=(30, 30, 30), font=font)
    canvas.save(out)


def cmd_axis(args: argparse.Namespace) -> None:
    import torch

    from media_index.omnievie_backend import OmniEVIE4BBackend

    axes = [a.strip() for a in args.axes.read_text(encoding="utf-8").splitlines() if a.strip()]
    paths, _ = catalog(args.db, args.root)
    recs = {
        cap: load_records(d / "omnievie_records.npz")
        for cap, d in zip(CAPS, args.runs, strict=True)
    }
    paths = [p for p in paths if all(p in r for r in recs.values())]
    arrays = {cap: record_arrays([recs[cap][p] for p in paths]) for cap in CAPS}
    backend = OmniEVIE4BBackend(max_image_tokens=4096)  # text queries do not use the image cap
    text_mu = backend.encode_texts(axes, device="gpu")
    queries = [backend.encode_query_with_weights(a, device="gpu") for a in axes]
    backend.unload_gpu()
    scores: dict[tuple[int, str], np.ndarray] = {}
    for cap in CAPS:
        mu, cents, valid = arrays[cap]
        c, v = torch.from_numpy(cents).cuda(), torch.from_numpy(valid).cuda()
        for j, q in enumerate(queries):
            scores[(cap, f"mu_avg:{j}")] = mu @ text_mu[j]
            scores[(cap, f"maxsim:{j}")] = gated_maxsim(q, c, v)
        del c, v
    rng = random.Random(args.seed)
    key: dict[str, Any] = {"axes": axes, "sheets": []}
    report: dict[str, Any] = {"axes": len(axes), "top": args.top, "spearman_between_caps": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    for j, axis in enumerate(axes):
        picks: dict[str, list[int]] = {}
        for path_kind in ("mu_avg", "maxsim"):
            for cap in CAPS:
                s = scores[(cap, f"{path_kind}:{j}")]
                picks[f"{path_kind}:{cap}"] = topk_rows(s, args.top).tolist()
            report["spearman_between_caps"].setdefault(path_kind, []).append(
                spearman(scores[(4096, f"{path_kind}:{j}")], scores[(1024, f"{path_kind}:{j}")])
            )
        union = sorted({i for v in picks.values() for i in v})
        repeats = rng.sample(union, max(1, len(union) // 10))
        shown = union + repeats
        rng.shuffle(shown)
        numbered = list(enumerate(shown, 1))
        sheet = args.out / f"axis_{j + 1:02d}.png"
        contact_sheet([(num, paths[i]) for num, i in numbered], f"Axis {j + 1}: {axis}", sheet)
        key["sheets"].append(
            {
                "axis": axis,
                "sheet": sheet.name,
                "items": {str(num): int(i) for num, i in numbered},
                "picks": picks,
            }
        )
    write_json(args.out / "axis_key.json", key)  # the judge never sees this file
    write_json(args.out / "axis.json", report)
    log(json.dumps(report, indent=1))


VERDICTS = ("yes", "no", "unsure", "refused")


def score_judgments(
    key: dict[str, Any], judgments: dict[str, dict[str, str]], *, seed: int
) -> dict[str, Any]:
    """Precision of each side's picks from blind per-thumbnail verdicts.

    ``key`` maps each sheet's thumbnail numbers to catalog items and holds every side's picks;
    an item shown twice is scored by its first verdict and the pair measures the judge's
    consistency. Every number needs one of ``VERDICTS``; unsure and refused leave the pick out
    of the precision on every side that picked it.
    """
    hits: dict[str, list[float]] = {}
    axis_ids: dict[str, list[int]] = {}
    agree = repeats = unjudged = 0
    for j, sheet in enumerate(key["sheets"]):
        verdicts = judgments[sheet["sheet"]]
        if set(verdicts) != set(sheet["items"]):
            raise ValueError(f"{sheet['sheet']}: verdict numbers differ from the sheet's")
        bad = {v for v in verdicts.values() if v not in VERDICTS}
        if bad:
            raise ValueError(f"{sheet['sheet']}: verdicts outside {VERDICTS}: {sorted(bad)}")
        by_item: dict[int, list[str]] = {}
        for num, item in sheet["items"].items():
            by_item.setdefault(int(item), []).append(verdicts[num])
        for vs in by_item.values():
            if len(vs) > 1:
                agree += vs[0] == vs[1]
                repeats += 1
        for side, picked in sheet["picks"].items():
            for i in picked:
                v = by_item[int(i)][0]
                if v not in ("yes", "no"):
                    unjudged += 1
                hits.setdefault(side, []).append(
                    np.nan if v not in ("yes", "no") else float(v == "yes")
                )
                axis_ids.setdefault(side, []).append(j)
    report: dict[str, Any] = {
        "judge_repeat_agreement": agree / repeats if repeats else None,
        "judge_repeats": repeats,
        "unjudged_picks": unjudged,
        "picks": sum(len(v) for v in hits.values()),
        "precision": {side: judged_mean(np.array(v)) for side, v in hits.items()},
    }
    for path_kind in ("mu_avg", "maxsim"):
        a, b = np.array(hits[f"{path_kind}:4096"]), np.array(hits[f"{path_kind}:1024"])
        ax_a = np.array(axis_ids[f"{path_kind}:4096"])
        ax_b = np.array(axis_ids[f"{path_kind}:1024"])
        diffs = [
            judged_mean(b[ax_b == j]) - judged_mean(a[ax_a == j])
            for j in sorted(set(ax_a.tolist()))
        ]
        # An axis with no judged pick on one side has no difference to average.
        per_axis = np.array([d for d in diffs if not np.isnan(d)])
        report[f"{path_kind}: 1024 - 4096 per-axis mean"] = {
            **bootstrap_mean_ci(per_axis, seed=seed),
            "axes_without_judged_picks": len(diffs) - len(per_axis),
        }
    return report


def judged_mean(values: np.ndarray) -> float:
    """Mean over the judged (non-NaN) entries; NaN when none was judged."""
    judged = values[~np.isnan(values)]
    return float(judged.mean()) if judged.size else float("nan")


def cmd_judged(args: argparse.Namespace) -> None:
    key = json.loads((args.out / "axis_key.json").read_text(encoding="utf-8"))
    judgments = json.loads(args.judgments.read_text(encoding="utf-8"))
    report = score_judgments(key, judgments, seed=args.seed)
    write_json(args.out / "judged.json", report)
    log(json.dumps(report, indent=1))


# --------------------------------------------------------------------------- report

OMNIEVIE_4096 = "omnievie-4b"
OMNIEVIE_1024 = (
    "omnievie-4b-tok1024"  # bakeoff_encoders.OMNIEVIE_TOK1024 (that module imports torch)
)
P1_MARGIN = 0.02  # nDCG@10
P2_MARGIN = 0.01  # creator precision@10


def decide(
    p1: dict[str, float], p2: dict[str, float], cost_verdicts: Sequence[str]
) -> dict[str, Any]:
    """The pre-registered decision rule on the two primaries' 1024 - 4096 CIs and the cost test.

    A primary "favours" a cap when its CI excludes 0 in that cap's direction; a cap is
    "non-inferior" when neither CI reaches past the margin against it.
    """
    noninferior_1024 = p1["ci_low"] > -P1_MARGIN and p2["ci_low"] > -P2_MARGIN
    noninferior_4096 = p1["ci_high"] < P1_MARGIN and p2["ci_high"] < P2_MARGIN
    favours_1024 = p1["ci_low"] > 0 or p2["ci_low"] > 0
    favours_4096 = p1["ci_high"] < 0 or p2["ci_high"] < 0
    cheaper_1024 = all(v == "1024 faster" for v in cost_verdicts)
    rules = {
        "1024: non-inferior on both primaries and clearly cheaper": noninferior_1024
        and cheaper_1024,
        "1024: a primary favours 1024 and 1024 is non-inferior": favours_1024 and noninferior_1024,
        "4096: a primary favours 4096 and 4096 is non-inferior": favours_4096 and noninferior_4096,
    }
    winners = {rule.split(":")[0] for rule, holds in rules.items() if holds}
    return {
        "margins": {"P1_ndcg10": P1_MARGIN, "P2_creator_precision": P2_MARGIN, "cost": MIN_EFFECT},
        "rules": rules,
        "outcome": f"default {winners.pop()}"
        if len(winners) == 1
        else "no single winner: post the options on the issue and keep the default",
    }


def cmd_report(args: argparse.Namespace) -> None:
    """Publishable aggregates only: no paths, folder names, axis texts or picks."""
    from run_bakeoff import runtime_info

    def load(path: Path) -> Any:
        return json.loads(path.read_text(encoding="utf-8"))

    bench = load(args.out / "bench" / "bench.json")
    pages = load(args.out / "pages.json")
    neighbours = load(args.out / "neighbours.json")
    v1 = load(args.public_run_dir / "report_v1queries.json")
    p1 = pages["metrics"]["ndcg10"]
    p1_diff = p1[f"{OMNIEVIE_1024} - {OMNIEVIE_4096}"]  # raises if the sides were swapped
    p2 = neighbours["creator_precision_at_10_mu_avg"]
    cost = {kind: {k: w[k] for k in w if k != "passes"} for kind, w in bench["workloads"].items()}
    runtime = runtime_info()
    runtime.pop("load_average", None)
    # The GPU steps ran on this base commit plus the eval code committed with these results.
    runtime["base_commit"] = runtime.pop("git_commit")
    runtime["gdn_kernel"] = "torch"  # every GPU step blocked flash-linear-attention
    out = {
        "issue": "media-index#66",
        "question": "OmniEVIE-4B default max_image_tokens: 1024 (the checkpoint's "
        "processor_config) vs 4096 (the omnievie 1.0.0 override, current default)",
        "decision": decide(p1_diff, p2["1024 - 4096"], [w["verdict"] for w in cost.values()]),
        "affected_images": load(args.out / "grids.json"),
        "primary": {
            "P1_vidore_v3_page_ndcg10_all_english_queries": pages,
            "P2_catalog_creator_precision_at_10_mu_avg": p2,
            "cost_end_to_end": cost,
        },
        "descriptive": {
            "catalog_neighbours": {
                k: v for k, v in neighbours.items() if k != "creator_precision_at_10_mu_avg"
            },
            "catalog_axis_spearman_between_caps": load(args.out / "axis" / "axis.json"),
            "catalog_axis_blind_judged_top20": load(args.out / "axis" / "judged.json"),
            "public_bakeoff_v1_100_query_mixed_corpus": {
                "per_kind": {m: r["metrics"]["per_kind"] for m, r in v1["models"].items()},
                "macro_mrr": {m: r["metrics"]["macro_mrr"] for m, r in v1["models"].items()},
                "within_kind_mrr": {
                    m: r["exploratory"]["first_relevant_rank_within_kind"]
                    for m, r in v1["models"].items()
                },
                "paired_1024_minus_4096": next(iter(v1["paired_vs_omnievie"].values())),
            },
            "page_full_encode_contended": {
                m: load(args.public_run_dir / m / "result.json")["encode"]["page"]
                for m in v1["models"]
            },
            "bench_passes": {kind: w["passes"] for kind, w in bench["workloads"].items()},
            "bench_conditions": {
                k: bench[k]
                for k in ("torch_threads", "nproc", "resident_vram_mib", "load_average_end")
            },
        },
        "runtime": runtime,
    }
    write_json(args.results, out)
    log(json.dumps(out["decision"], indent=1))


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    def catalog_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--db", type=Path, required=True, help="media-index index.db (read-only)")
        p.add_argument("--root", required=True, help="catalog root prefix, with trailing slash")

    def seed_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=66)

    p = sub.add_parser("grids")
    catalog_args(p)
    p.add_argument("--dataset", type=Path, required=True, help="public bakeoff dataset.json")
    p.add_argument("--out", type=Path, required=True)
    seed_arg(p)

    p = sub.add_parser("encode")
    catalog_args(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True, help="shared GPU flock file")
    p.add_argument("--max-image-tokens", type=int, choices=CAPS, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--chunk-s", type=float, default=600.0, help="seconds per GPU lock hold")

    p = sub.add_parser("bench")
    catalog_args(p)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", type=int, default=6)
    p.add_argument("--warmup", type=int, default=1)
    seed_arg(p)

    p = sub.add_parser("pages")
    p.add_argument("--run-dir", type=Path, required=True, help="run_bakeoff.py run dir")
    p.add_argument(
        "--models", nargs=2, default=[OMNIEVIE_4096, OMNIEVIE_1024], help="4096 side, 1024 side"
    )
    p.add_argument("--vidore-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    seed_arg(p)

    p = sub.add_parser("neighbours")
    catalog_args(p)
    p.add_argument("--runs", type=Path, nargs=2, required=True, help="encode dirs: 4096 then 1024")
    p.add_argument("--split-folder", action="append", default=[], help="label by subfolder")
    p.add_argument("--exclude-anchor-folder", action="append", default=[])
    p.add_argument("--bench-dir", type=Path, default=None)
    p.add_argument("--maxsim-anchors", type=int, default=500)
    p.add_argument("--out", type=Path, required=True)
    seed_arg(p)

    p = sub.add_parser("axis")
    catalog_args(p)
    p.add_argument("--runs", type=Path, nargs=2, required=True, help="encode dirs: 4096 then 1024")
    p.add_argument("--axes", type=Path, required=True, help="one text axis per line")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--out", type=Path, required=True)
    seed_arg(p)

    p = sub.add_parser("judged")
    p.add_argument("--out", type=Path, required=True, help="the axis output dir")
    p.add_argument("--judgments", type=Path, required=True)
    seed_arg(p)

    p = sub.add_parser("report")
    p.add_argument("--out", type=Path, required=True, help="the private results dir")
    p.add_argument("--public-run-dir", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True, help="the published JSON")

    args = parser.parse_args(argv)
    sys.modules["fla"] = None  # type: ignore[assignment]  # torch Gated DeltaNet path, as in prod
    if args.cmd not in ("grids", "judged", "report"):
        import torch

        torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    {
        "grids": cmd_grids,
        "encode": cmd_encode,
        "bench": cmd_bench,
        "pages": cmd_pages,
        "neighbours": cmd_neighbours,
        "axis": cmd_axis,
        "judged": cmd_judged,
        "report": cmd_report,
    }[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
