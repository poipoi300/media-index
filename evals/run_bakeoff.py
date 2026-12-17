"""Run the ``media-index#2`` live GPU retrieval bakeoff on a dataset JSON.

Models run strictly one after another on the single GPU so VRAM and throughput numbers are
uncontended. Encoded representations are checkpointed per model and kind on a time budget
(``--checkpoint-every``), so a crash or OOM loses at most a couple of minutes; rerunning the
same command resumes. Throughput only counts items encoded in the current process.

    python evals/run_bakeoff.py \
        --dataset ~/.cache/media-index/evals/public-bakeoff-v1/dataset.json \
        --run-dir ~/.cache/media-index/evals/runs/public-bakeoff-v1 --models omnievie-4b wemm-4b

Then aggregate (CPU only) into ``evals/results``:

    python evals/run_bakeoff.py --dataset ... --run-dir ... --report evals/results/bakeoff_public_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO), str(_REPO / "src")]

from evals.ovis_protocol import OVIS_LAST_TOKEN, OVIS_REVISION  # noqa: E402

KINDS_ORDER = ("image", "page", "video", "text", "audio")
TOP_K_SAVED = 100


def save_reps(path: Path, reps: dict[str, np.ndarray]) -> None:
    """Atomic ``.npz`` of variable-length 2D representations (ids, concat rows, offsets)."""
    ids = list(reps)
    mats = [np.atleast_2d(reps[i]) for i in ids]
    offsets = np.cumsum([0] + [m.shape[0] for m in mats])
    data = np.concatenate(mats) if mats else np.zeros((0, 1), dtype=np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=np.asarray(ids, dtype=np.str_), data=data, offsets=offsets)
    os.replace(tmp, path)


def load_reps(path: Path, *, single_vector: bool) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path) as z:
        # Each ``z[key]`` decompresses a fresh copy: read every array exactly once.
        ids, data, off = z["ids"], z["data"], z["offsets"]
    rows = [data[off[i] : off[i + 1]] for i in range(len(ids))]
    return {str(i): (r[0] if single_vector else r) for i, r in zip(ids, rows, strict=True)}


def write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def check_condition(path: Path, expected: dict[str, Any], *, create: bool = False) -> None:
    """Bind checkpoints and results to one condition in a dedicated directory."""
    manifest = path / "condition.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) == expected:
        return
    if create and not any(path.iterdir()):
        write_json(manifest, expected)
        return
    raise ValueError(f"Missing or mismatched condition in {path}; use a fresh run directory")


def media_items(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        item
        for item in dataset["items"]
        if item["kind"] not in ("text", "audio") or not item.get("text")
    ]


def media_sha256(paths: list[Path]) -> str:
    media_hash = hashlib.sha256()
    for path in paths:
        with path.open("rb") as source:
            media_hash.update(hashlib.file_digest(source, "sha256").digest())
    return media_hash.hexdigest()


def ovis_mixed_condition(dataset: dict[str, Any]) -> dict[str, str]:
    return {
        "condition": OVIS_LAST_TOKEN,
        "revision": OVIS_REVISION,
        "dataset_sha256": hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest(),
        "media_sha256": media_sha256([Path(item["path"]) for item in media_items(dataset)]),
    }


def snapshot_media(paths: list[Path], directory: Path, expected_hash: str) -> list[Path]:
    """Verify a private copy of the input bytes the encoder will actually open."""
    copies = []
    for index, source in enumerate(paths):
        dest = directory / f"{index}{source.suffix}"
        copyfile(source, dest)
        copies.append(dest)
    if media_sha256(copies) != expected_hash:
        raise ValueError("Ovis media changed while preparing the input copy")
    return copies


def runtime_info() -> dict[str, Any]:
    import importlib.metadata as md

    import torch  # type: ignore[import-not-found]

    def ver(pkg: str) -> str | None:
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0)))
        if torch.cuda.is_available()
        else None,
        "nvidia_smi": smi,
        "packages": {
            p: ver(p)
            for p in (
                "transformers",
                "sentence-transformers",
                "flash-attn",
                "flash-linear-attention",
                "triton",
                "omnievie",
                "accelerate",
                "faster-whisper",
            )
        },
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=_REPO, check=False
        ).stdout.strip(),
        "load_average": os.getloadavg(),
        "gdn_kernel": "torch" if "fla" in sys.modules and sys.modules["fla"] is None else "fla",
    }


def run_model(
    name: str, dataset: dict[str, Any], run_dir: Path, *, checkpoint_every: float
) -> None:
    from bakeoff_encoders import make_encoder  # type: ignore[import-not-found]

    enc = make_encoder(name)
    mdir = run_dir / name
    mdir.mkdir(parents=True, exist_ok=True)
    if name != OVIS_LAST_TOKEN:
        _encode_model(name, enc, dataset, mdir, checkpoint_every=checkpoint_every)
        return

    condition = ovis_mixed_condition(dataset)
    check_condition(mdir, condition, create=True)
    with TemporaryDirectory(prefix="ovis-media-", dir=mdir) as media_dir:
        snapshot = {**dataset, "items": [dict(item) for item in dataset["items"]]}
        items = media_items(snapshot)
        copies = snapshot_media(
            [Path(item["path"]) for item in items], Path(media_dir), condition["media_sha256"]
        )
        for item, copy in zip(items, copies, strict=True):
            item["path"] = str(copy)
        _encode_model(name, enc, snapshot, mdir, checkpoint_every=checkpoint_every)


def _encode_model(
    name: str, enc: Any, dataset: dict[str, Any], mdir: Path, *, checkpoint_every: float
) -> None:
    single = enc.representation == "single_vector"
    corrected_ovis = name == OVIS_LAST_TOKEN
    result_path = mdir / "result.json"
    result: dict[str, Any] = json.loads(result_path.read_text()) if result_path.exists() else {}
    result.update({"model": name, "model_id": enc.model_id, "representation": enc.representation})
    t0 = time.perf_counter()
    enc.load()
    result["load_seconds"] = round(time.perf_counter() - t0, 2)
    import torch

    result["resident_vram_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)

    corpus: dict[str, np.ndarray] = {}
    kinds = {it["item_id"]: it["kind"] for it in dataset["items"]}
    result.setdefault("encode", {})
    for kind in KINDS_ORDER:
        items = [it for it in dataset["items"] if it["kind"] == kind]
        if not items:
            continue
        ckpt = mdir / f"reps-{kind}.npz"
        done = load_reps(ckpt, single_vector=single)
        before = len(done)

        stats = enc.encode_kind(
            kind,
            items,
            done,
            checkpoint=lambda d, p=ckpt: save_reps(p, d),
            checkpoint_every_s=checkpoint_every,
        )
        prev = result["encode"].get(kind, {})
        if stats.items:
            result["encode"][kind] = {
                "items_total": len(items),
                "items_timed": stats.items,
                "resumed_from": before,
                "seconds": round(stats.seconds, 2),
                "files_per_sec": round(stats.items / max(stats.seconds, 1e-9), 3),
                "peak_vram_mib": round(stats.peak_vram_mib, 1),
                "errors": stats.errors,
            }
        elif prev:
            result["encode"][kind] = prev
        corpus.update(done)
        if not corrected_ovis:
            write_json(result_path, result)
        print(
            f"[{name}] {kind}: {len(done)}/{len(items)} encoded, {result['encode'].get(kind)}",
            flush=True,
        )

    t0 = time.perf_counter()
    q_texts = [q["query"] for q in dataset["queries"]]
    q_reps = enc.encode_queries(q_texts)
    if corrected_ovis and (
        corpus.keys() != kinds.keys()
        or len(corpus) != len(dataset["items"])
        or not all(np.isfinite(rep).all() for rep in (*corpus.values(), *q_reps))
    ):
        raise ValueError("Ovis mixed bakeoff requires complete, finite embeddings")
    result["query_encode_seconds"] = round(time.perf_counter() - t0, 2)
    rankings: dict[str, Any] = {}
    for q, rep in zip(dataset["queries"], q_reps, strict=True):
        scores = enc.score(rep, corpus, kinds)
        order = sorted(scores, key=lambda u: (-scores[u], u))
        rel = set(q["relevant_ids"])
        first = next((i + 1 for i, u in enumerate(order) if u in rel), None)
        # Post-hoc, exploratory: the rank among items of the query's own kind (a search
        # filtered by kind, which is how OmniEVIE's reference usage scopes its index).
        own = [u for u in order if kinds[u] == q["kind"]]
        within = next((i + 1 for i, u in enumerate(own) if u in rel), None)
        row = {
            "first_relevant_rank": first,
            "first_relevant_rank_within_kind": within,
            "top": order[:TOP_K_SAVED],
        }
        if name == "omnievie-4b":
            # Exploratory: score video candidates with the general query too.
            alt = enc.score(rep, corpus, kinds, video_query_for_video=False)
            alt_order = sorted(alt, key=lambda u: (-alt[u], u))
            row["first_relevant_rank_general_query"] = next(
                (i + 1 for i, u in enumerate(alt_order) if u in rel), None
            )
        rankings[q["query_id"]] = row
    if corrected_ovis:
        # Publish ranks with their completion metadata in one atomic replacement.
        result["rankings"] = rankings
    else:
        write_json(mdir / "rankings.json", rankings)
    result["num_corpus"] = len(corpus)
    result["missing_items"] = sorted(set(kinds) - set(corpus))

    if name == "omnievie-4b":
        result["localization"] = page_localization(enc, dataset)
    write_json(result_path, result)
    enc.unload()


def page_localization(enc: Any, dataset: dict[str, Any]) -> dict[str, Any]:
    """OmniEVIE page-box localization on the oracle target page of each boxed page query.

    ``top_box`` follows the official ``localize_image`` default (clusters whose box covers more
    than 5% of the page are skipped); it is rebuilt here from one unfiltered call so the heat map
    can also be scored. ``heat_lift`` is the share of query-match heat inside the annotated box
    divided by the box's share of the page: 1.0 is chance.
    """
    from evals.multimodal_eval import box_iou
    from PIL import Image

    max_area = 0.05
    model = enc.backend._ensure_loaded("gpu")
    gate = enc.backend._gate
    items = {it["item_id"]: it for it in dataset["items"]}
    rows = []
    for q in dataset["queries"]:
        if q["kind"] != "page" or not q.get("target_box"):
            continue
        encoded = model.encode_query(text=q["query"], target="image")
        weights = gate.weights(
            encoded.vectors, encoded.vision_mask, encoded.aug_mask, encoded.has_text
        )
        with Image.open(items[q["target_box_item"]]["path"]) as img:
            loc = model.localize_image(
                encoded, img.convert("RGB"), weights=weights, max_area_ratio=None
            )
        gt = tuple(q["target_box"])
        small = [
            h
            for h in loc.token_hits
            if (h["box_norm"][2] - h["box_norm"][0]) * (h["box_norm"][3] - h["box_norm"][1])
            <= max_area
        ]
        pred = tuple(max(small, key=lambda h: h["contribution"])["box_norm"]) if small else None
        iou = box_iou(pred, gt) if pred is not None else 0.0
        center_hit = (
            pred is not None
            and gt[0] <= (pred[0] + pred[2]) / 2 <= gt[2]
            and gt[1] <= (pred[1] + pred[3]) / 2 <= gt[3]
        )
        heat = loc.heat_map.numpy()
        gh, gw = heat.shape
        cy, cx = (np.mgrid[0:gh, 0:gw] + 0.5) / np.array([gh, gw])[:, None, None]
        inside = (cx >= gt[0]) & (cx <= gt[2]) & (cy >= gt[1]) & (cy <= gt[3])
        total = float(heat.sum())
        heat_in = float(heat[inside].sum()) / total if total > 0 else None
        area = float(inside.mean())
        rows.append(
            {
                "query_id": q["query_id"],
                "iou": iou,
                "center_in_gt": bool(center_hit),
                "pred": pred,
                "gt": gt,
                "heat_in_gt": heat_in,
                "gt_area": area,
                "heat_lift": heat_in / area if heat_in is not None and area > 0 else None,
                "min_cluster_area": min(
                    (
                        (h["box_norm"][2] - h["box_norm"][0])
                        * (h["box_norm"][3] - h["box_norm"][1])
                        for h in loc.token_hits
                    ),
                    default=None,
                ),
            }
        )
    n = len(rows)
    lifts = [r["heat_lift"] for r in rows if r["heat_lift"] is not None]
    return {
        "queries": n,
        "max_area_ratio": max_area,
        "no_prediction_rate": float(np.mean([r["pred"] is None for r in rows])) if n else None,
        "mean_iou": float(np.mean([r["iou"] for r in rows])) if n else None,
        "center_hit_rate": float(np.mean([r["center_in_gt"] for r in rows])) if n else None,
        "median_heat_lift": float(np.median(lifts)) if lifts else None,
        "median_min_cluster_area": float(
            np.median([r["min_cluster_area"] for r in rows if r["min_cluster_area"] is not None])
        )
        if n
        else None,
        "rows": rows,
    }


# --------------------------------------------------------------------------- report


def per_query_metrics(
    rankings: dict[str, Any], queries: list[dict[str, Any]], field: str = "first_relevant_rank"
) -> dict[str, dict[str, Any]]:
    out = {}
    for q in queries:
        r = rankings[q["query_id"]].get(field)
        out[q["query_id"]] = {
            "kind": q["kind"],
            "rr": 1.0 / r if r else 0.0,
            "r10": 1.0 if r and r <= 10 else 0.0,
            "r1": 1.0 if r == 1 else 0.0,
        }
    return out


def macro(metric: str, pq: dict[str, dict[str, Any]], ids: list[str] | None = None) -> float:
    ids = ids if ids is not None else list(pq)
    by_kind: dict[str, list[float]] = {}
    for i in ids:
        by_kind.setdefault(pq[i]["kind"], []).append(pq[i][metric])
    return float(np.mean([np.mean(v) for v in by_kind.values()]))


def paired_bootstrap(
    a: dict[str, dict[str, Any]],
    b: dict[str, dict[str, Any]],
    metric: str,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """95% CI of macro(metric, a) - macro(metric, b), resampling queries within each kind."""
    rng = np.random.default_rng(seed)
    by_kind: dict[str, list[str]] = {}
    for qid, row in a.items():
        by_kind.setdefault(row["kind"], []).append(qid)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ids = [qid for qs in by_kind.values() for qid in rng.choice(qs, size=len(qs), replace=True)]
        diffs[i] = macro(metric, a, ids) - macro(metric, b, ids)
    return {
        "diff": macro(metric, a) - macro(metric, b),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }


def build_report(dataset: dict[str, Any], run_dir: Path, models: list[str]) -> dict[str, Any]:
    queries = dataset["queries"]
    report: dict[str, Any] = {
        "dataset": dataset.get("name"),
        "num_items": len(dataset["items"]),
        "num_queries": len(queries),
        "items_per_kind": dict(Counter(it["kind"] for it in dataset["items"])),
        "queries_per_kind": dict(Counter(q["kind"] for q in queries)),
        "models": {},
    }
    pqs = {}
    for name in models:
        mdir = run_dir / name
        if name == OVIS_LAST_TOKEN:
            check_condition(mdir, ovis_mixed_condition(dataset))
        res = json.loads((mdir / "result.json").read_text())
        if name == OVIS_LAST_TOKEN:
            rankings = res.pop("rankings", None)
            if (
                res.get("model") != name
                or res.get("num_corpus") != len(dataset["items"])
                or res.get("missing_items") != []
                or not isinstance(rankings, dict)
                or rankings.keys() != {q["query_id"] for q in queries}
            ):
                raise ValueError("Ovis mixed bakeoff results are incomplete")
        else:
            rankings = json.loads((mdir / "rankings.json").read_text())
        pq = per_query_metrics(rankings, queries)
        pqs[name] = pq
        kinds = sorted({row["kind"] for row in pq.values()}, key=KINDS_ORDER.index)
        res["metrics"] = {
            "macro_mrr": macro("rr", pq),
            "macro_recall_at_10": macro("r10", pq),
            "macro_recall_at_1": macro("r1", pq),
            "per_kind": {
                k: {
                    m: float(np.mean([r[m] for r in pq.values() if r["kind"] == k]))
                    for m in ("rr", "r10", "r1")
                }
                for k in kinds
            },
        }
        exploratory = {}
        for field in ("first_relevant_rank_within_kind", "first_relevant_rank_general_query"):
            if all(field in r for r in rankings.values()):
                epq = per_query_metrics(rankings, queries, field)
                exploratory[field] = {
                    "macro_mrr": macro("rr", epq),
                    "per_kind_mrr": {
                        k: float(np.mean([r["rr"] for r in epq.values() if r["kind"] == k]))
                        for k in kinds
                    },
                }
        res["exploratory"] = exploratory
        report["models"][name] = res
    ref = "omnievie-4b"
    if ref in pqs:
        report["paired_vs_omnievie"] = {
            name: {m: paired_bootstrap(pqs[name], pqs[ref], m) for m in ("rr", "r10")}
            for name in pqs
            if name != ref
        }
    return report


def _delta(d: dict[str, float], digits: int) -> str:
    return f"{d['diff']:+.{digits}f} [{d['ci_low']:+.{digits}f}, {d['ci_high']:+.{digits}f}]"


def _counts(per_kind: dict[str, int]) -> str:
    return ", ".join(f"{n} {kind}" for kind, n in per_kind.items())


def render_markdown(report: dict[str, Any], runtime: dict[str, Any]) -> str:
    models = report["models"]
    model_labels = {
        name: name if name == OVIS_LAST_TOKEN else model["model_id"]
        for name, model in models.items()
    }
    kinds = [k for k in KINDS_ORDER if any(k in m["metrics"]["per_kind"] for m in models.values())]
    lines = [
        f"# Live GPU retrieval bakeoff: `{report['dataset']}` (`media-index#2`)",
        "",
        f"{report['num_items']} items in one mixed corpus ({_counts(report['items_per_kind'])}), "
        f"{report['num_queries']} text queries ({_counts(report['queries_per_kind'])}). "
        "Each query is ranked against every item of every kind.",
        "",
        "## Retrieval (primary metric: macro MRR over kinds)",
        "",
        "| Model | Macro MRR | Macro R@10 | Macro R@1 | "
        + " | ".join(f"{k} MRR / R@10" for k in kinds)
        + " |",
        "|---|---:|---:|---:|" + "---:|" * len(kinds),
    ]
    for key, m in sorted(models.items(), key=lambda entry: -entry[1]["metrics"]["macro_mrr"]):
        mt = m["metrics"]
        name = model_labels[key]
        cells = [
            f"{mt['per_kind'][k]['rr']:.3f} / {mt['per_kind'][k]['r10']:.2f}"
            if k in mt["per_kind"]
            else "n/a"
            for k in kinds
        ]
        lines.append(
            f"| `{name}` | **{mt['macro_mrr']:.3f}** | {mt['macro_recall_at_10']:.3f} | "
            f"{mt['macro_recall_at_1']:.3f} | " + " | ".join(cells) + " |"
        )
    if "paired_vs_omnievie" in report:
        lines += [
            "",
            "Paired bootstrap (10,000 resamples within kind) of model minus OmniEVIE-4B:",
            "",
            "| Model | Δ macro MRR [95% CI] | Δ macro R@10 [95% CI] |",
            "|---|---:|---:|",
        ]
        for name, d in report["paired_vs_omnievie"].items():
            lines.append(
                f"| `{model_labels[name]}` | {_delta(d['rr'], 3)} | {_delta(d['r10'], 3)} |"
            )
    lines += [
        "",
        "## Indexing throughput and VRAM (one run, see caveats)",
        "",
        "| Model | Load s | Resident VRAM MiB | "
        + " | ".join(f"{k} files/s (peak MiB)" for k in kinds)
        + " | Encode errors |",
        "|---|---:|---:|" + "---:|" * len(kinds) + "---:|",
    ]
    for key, m in models.items():
        enc = m.get("encode", {})
        cells = [
            f"{enc[k]['files_per_sec']:.2f} ({enc[k]['peak_vram_mib']:.0f})" if k in enc else "n/a"
            for k in kinds
        ]
        errs = sum(len(e.get("errors", [])) for e in enc.values())
        lines.append(
            f"| `{model_labels[key]}` | {m.get('load_seconds', 0):.0f} | "
            f"{m.get('resident_vram_mib', 0):.0f} | " + " | ".join(cells) + f" | {errs} |"
        )
    if any(m.get("exploratory") for m in models.values()):
        lines += [
            "",
            "## Post-hoc, exploratory (not part of the pre-registered rule)",
            "",
            "Within-kind: each query ranked only against items of its own kind, as with a "
            "kind-filtered search (OmniEVIE's reference usage scopes its index by modality). "
            "General query: OmniEVIE video candidates scored with the general query instead "
            "of the video-target query.",
            "",
            "| Model | Ranking | Macro MRR | " + " | ".join(f"{k} MRR" for k in kinds) + " |",
            "|---|---|---:|" + "---:|" * len(kinds),
        ]
        labels = {
            "first_relevant_rank_within_kind": "within kind",
            "first_relevant_rank_general_query": "mixed, general query for video",
        }
        for key, m in models.items():
            for field, e in m.get("exploratory", {}).items():
                cells = [f"{e['per_kind_mrr'].get(k, float('nan')):.3f}" for k in kinds]
                lines.append(
                    f"| `{model_labels[key]}` | {labels[field]} | {e['macro_mrr']:.3f} | "
                    + " | ".join(cells)
                    + " |"
                )
    loc = models.get("omnievie-4b", {}).get("localization")
    if loc and loc.get("queries"):
        lines += [
            "",
            "## OmniEVIE-4B page-box localization (oracle target page)",
            "",
            f"- {loc['queries']} ViDoRe V3 page queries with annotated answer boxes",
            f"- No `top_box` at the official {loc['max_area_ratio']:.0%} cluster-area cap: "
            f"**{loc['no_prediction_rate']:.0%}** of queries "
            f"(median smallest matched-cluster box: {loc['median_min_cluster_area']:.0%} of page)",
            f"- Mean IoU of `top_box` vs annotated box: **{loc['mean_iou']:.3f}**",
            f"- Predicted box centre inside the annotated box: **{loc['center_hit_rate']:.2%}**",
            "- Median heat-map lift (share of match heat inside the box / box share of page; "
            f"1.0 = chance): **{loc['median_heat_lift']:.2f}**",
        ]
    lines += [
        "",
        "## Runtime",
        "",
        f"- GPU: `{runtime.get('nvidia_smi')}` (SM {runtime.get('compute_capability')})",
        f"- torch `{runtime.get('torch')}` (CUDA {runtime.get('cuda_runtime')}), "
        + ", ".join(f"{k} `{v}`" for k, v in runtime.get("packages", {}).items() if v),
        f"- Host load average at report time: {runtime.get('load_average')}",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--video-localization", type=Path, help="Pinned MomentBench data directory")
    parser.add_argument(
        "--video-model-snapshot", type=Path, help="Local pinned OmniEVIE-4B snapshot"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--checkpoint-every", type=float, default=120.0)
    parser.add_argument("--report", type=Path, default=None, help="Write <path>.json and <path>.md")
    parser.add_argument("--nsynth-run-dir", type=Path, help="Passing NSynth run for corrected Ovis")
    parser.add_argument(
        "--gdn-kernel",
        choices=("torch", "fla"),
        default="torch",
        help="Gated DeltaNet kernels for the Qwen3.5 models (OmniEVIE, WeMM). 'torch' blocks the "
        "flash-linear-attention import so transformers uses its reference path: fla on Triton "
        "3.6 is unsupported on Blackwell and drifts more under batching.",
    )
    args = parser.parse_args(argv)
    if args.gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]  # ImportError -> torch fallback
    if args.video_localization is not None:
        if args.video_model_snapshot is None or args.report is None:
            parser.error("--video-localization requires --video-model-snapshot and --report")
        if args.models is not None or args.gdn_kernel != "torch":
            parser.error(
                "the video localization condition uses OmniEVIE-4B and the torch GDN kernel"
            )
        if not np.isfinite(args.checkpoint_every) or args.checkpoint_every <= 0:
            parser.error("--checkpoint-every must be positive and finite")
        from evals.video_localization import run

        run(
            args.video_localization,
            args.video_model_snapshot,
            args.run_dir,
            args.report,
            args.checkpoint_every,
        )
        return 0
    if args.video_model_snapshot is not None:
        parser.error("--video-model-snapshot requires --video-localization")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bakeoff_encoders import ENCODER_NAMES

    models = args.models or list(ENCODER_NAMES)
    if OVIS_LAST_TOKEN in models and args.report is None:
        from evals.ovis_nsynth import require_pass

        if args.nsynth_run_dir is None:
            parser.error(f"{OVIS_LAST_TOKEN} requires --nsynth-run-dir")
        try:
            require_pass(args.nsynth_run_dir)
        except ValueError as exc:
            parser.error(str(exc))
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.report is not None:
        runtime = runtime_info()
        report = build_report(dataset, args.run_dir, models)
        report["runtime"] = runtime
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report.with_suffix(".json"), report)
        args.report.with_suffix(".md").write_text(
            render_markdown(report, runtime), encoding="utf-8"
        )
        return 0
    write_json(args.run_dir / "runtime.json", runtime_info())
    for name in models:
        run_model(name, dataset, args.run_dir, checkpoint_every=args.checkpoint_every)
    return 0


if __name__ == "__main__":
    sys.exit(main())
