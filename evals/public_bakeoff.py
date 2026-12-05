"""Build the reproducible public mixed-media bakeoff dataset for ``media-index#2``.

Stands in for the personal ~100-query folder until one exists. Every source is public and
pinned by Hugging Face repo id; sampling is seeded. Output is the ``evals/multimodal_eval.py``
dataset JSON (``items`` + ``queries``) whose ``path`` fields point at real files on disk, so
each backend encodes the actual media the indexer would see.

Kinds (100 queries each, one mixed corpus so cross-modal confusions count):
  - ``image``: Flickr30k 1K test photos (``nlphuji/flickr_1k_test_image_text_retrieval``),
    1000 images; query = first caption of a sampled image.
  - ``page``: ViDoRe V3 computer-science + HR page images (``vidore/vidore_v3_*``, CC-BY-4.0);
    English queries, graded qrels, answer bounding boxes for page-box localization.
  - ``video``: MSR-VTT 1K-A test clips (``friedrichor/MSR-VTT``); 300-clip corpus.
  - ``text``: SciFact (``mteb/scifact``, CC-BY-SA-4.0) test claims over a 1000-abstract corpus.

Run with the GPU eval environment (needs ``polars``):

    python evals/public_bakeoff.py --out ~/.cache/media-index/evals/public-bakeoff-v1
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

PUBLIC_ROOT = Path.home() / ".cache" / "media-index" / "evals" / "public"
SEED = 20261204
QUERIES_PER_KIND = 100
VIDEO_CORPUS = 300
TEXT_CORPUS = 1000
VIDORE_DOMAINS = ("vidore_v3_computer_science", "vidore_v3_hr")

SOURCES: dict[str, tuple[str, list[str]]] = {
    "flickr_1k_test_image_text_retrieval": (
        "nlphuji/flickr_1k_test_image_text_retrieval",
        ["test_1k_flickr.csv", "images_flickr_1k_test.zip"],
    ),
    "vidore_v3_computer_science": ("vidore/vidore_v3_computer_science", []),
    "vidore_v3_hr": ("vidore/vidore_v3_hr", []),
    "MSR-VTT": ("friedrichor/MSR-VTT", ["msrvtt_test_1k.json", "MSRVTT_Videos.zip"]),
    "scifact": ("mteb/scifact", []),
}


def fetch_sources(root: Path) -> None:
    """Download each public source once with the Hugging Face CLI (skips existing dirs)."""
    for local, (repo, files) in SOURCES.items():
        target = root / local
        if target.exists() and any(target.iterdir()):
            continue
        cmd = ["hf", "download", "--repo-type", "dataset", repo, *files, "--local-dir", str(target)]
        if not files:
            cmd += ["--exclude", "pdfs/*"]
        subprocess.run(cmd, check=True)


def _flickr(root: Path, out: Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    src = root / "flickr_1k_test_image_text_retrieval"
    img_dir = out / "image"
    img_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src / "images_flickr_1k_test.zip") as zf:
        names = {Path(n).name: n for n in zf.namelist() if n.lower().endswith(".jpg")}
        rows = list(csv.DictReader((src / "test_1k_flickr.csv").open(encoding="utf-8")))
        items = []
        for row in rows:
            dest = img_dir / row["filename"]
            if not dest.exists():
                dest.write_bytes(zf.read(names[row["filename"]]))
            items.append(
                {
                    "item_id": f"image:{row['filename']}",
                    "path": str(dest),
                    "kind": "image",
                    "category": "photo",
                }
            )
    picks = rng.sample(rows, QUERIES_PER_KIND)
    queries = [
        {
            "query_id": f"q-image-{i:03d}",
            "query": json.loads(r["raw"])[0],
            "kind": "image",
            "relevant_ids": [f"image:{r['filename']}"],
        }
        for i, r in enumerate(picks)
    ]
    return items, queries


def _vidore(root: Path, out: Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    import polars as pl
    from PIL import Image

    page_dir = out / "page"
    page_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    candidates: list[dict] = []
    for domain in VIDORE_DOMAINS:
        src = root / domain
        corpus = pl.read_parquet(src / "corpus" / "*.parquet")
        sizes: dict[str, tuple[int, int]] = {}
        for row in corpus.iter_rows(named=True):
            cid = str(row["corpus_id"])
            dest = page_dir / f"{domain}-{cid}.png"
            if not dest.exists():
                with Image.open(io.BytesIO(row["image"]["bytes"])) as img:
                    img.convert("RGB").save(dest)
            with Image.open(dest) as img:
                sizes[cid] = img.size
            items.append(
                {
                    "item_id": f"page:{domain}:{cid}",
                    "path": str(dest),
                    "kind": "page",
                    "category": domain.removeprefix("vidore_v3_"),
                    "page": int(row["page_number_in_doc"]),
                    "text": "",
                }
            )
        queries = pl.read_parquet(src / "queries" / "*.parquet").filter(
            pl.col("language") == "english"
        )
        qrels = pl.read_parquet(src / "qrels" / "*.parquet").with_columns(
            pl.col("query_id").cast(pl.Utf8),
            pl.col("corpus_id").cast(pl.Utf8),
            pl.col("score").cast(pl.Int32),
        )
        for q in queries.iter_rows(named=True):
            rel = qrels.filter((pl.col("query_id") == str(q["query_id"])) & (pl.col("score") > 0))
            if rel.height == 0:
                continue
            best = rel.sort("score", descending=True).row(0, named=True)
            raw_boxes = best["bounding_boxes"]
            boxes = ast.literal_eval(raw_boxes) if isinstance(raw_boxes, str) else raw_boxes or []
            box = None
            if boxes:
                w, h = sizes[str(best["corpus_id"])]
                b = boxes[0]
                box = [b["x1"] / w, b["y1"] / h, b["x2"] / w, b["y2"] / h]
            candidates.append(
                {
                    "query": q["query"],
                    "kind": "page",
                    "domain": domain,
                    "relevant_ids": [f"page:{domain}:{c}" for c in rel["corpus_id"].to_list()],
                    "target_box_item": f"page:{domain}:{best['corpus_id']}",
                    "target_box": box,
                }
            )
    per_domain = QUERIES_PER_KIND // len(VIDORE_DOMAINS)
    picks: list[dict] = []
    for domain in VIDORE_DOMAINS:
        pool = [c for c in candidates if c["domain"] == domain]
        picks.extend(rng.sample(pool, per_domain))
    queries = [
        {
            "query_id": f"q-page-{i:03d}",
            "query": c["query"],
            "kind": "page",
            "relevant_ids": c["relevant_ids"],
            "target_box": c["target_box"],
            "target_box_item": c["target_box_item"],
        }
        for i, c in enumerate(picks)
    ]
    return items, queries


def _msrvtt(root: Path, out: Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    src = root / "MSR-VTT"
    vid_dir = out / "video"
    vid_dir.mkdir(parents=True, exist_ok=True)
    rows = json.loads((src / "msrvtt_test_1k.json").read_text(encoding="utf-8"))
    corpus_rows = rng.sample(rows, VIDEO_CORPUS)
    query_rows = rng.sample(corpus_rows, QUERIES_PER_KIND)
    with zipfile.ZipFile(src / "MSRVTT_Videos.zip") as zf:
        names = {Path(n).name: n for n in zf.namelist() if n.endswith(".mp4")}
        for row in corpus_rows:
            dest = vid_dir / row["video"]
            if not dest.exists():
                dest.write_bytes(zf.read(names[row["video"]]))
    items = [
        {
            "item_id": f"video:{r['video_id']}",
            "path": str(vid_dir / r["video"]),
            "kind": "video",
            "category": f"msrvtt-{r['category']}",
        }
        for r in corpus_rows
    ]
    queries = [
        {
            "query_id": f"q-video-{i:03d}",
            "query": r["caption"],
            "kind": "video",
            "relevant_ids": [f"video:{r['video_id']}"],
        }
        for i, r in enumerate(query_rows)
    ]
    return items, queries


def _scifact(root: Path, out: Path, rng: random.Random) -> tuple[list[dict], list[dict]]:
    src = root / "scifact"
    txt_dir = out / "text"
    txt_dir.mkdir(parents=True, exist_ok=True)
    docs = {
        d["_id"]: d
        for d in map(json.loads, (src / "corpus.jsonl").read_text(encoding="utf-8").splitlines())
    }
    claims = {
        q["_id"]: q["text"]
        for q in map(json.loads, (src / "queries.jsonl").read_text(encoding="utf-8").splitlines())
    }
    qrels: dict[str, list[str]] = {}
    with (src / "qrels" / "test.tsv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], []).append(row["corpus-id"])
    qids = rng.sample(sorted(qrels), QUERIES_PER_KIND)
    needed = {cid for q in qids for cid in qrels[q]}
    distractors = rng.sample(sorted(set(docs) - needed), TEXT_CORPUS - len(needed))
    items = []
    for cid in sorted(needed) + distractors:
        dest = txt_dir / f"{cid}.txt"
        doc = docs[cid]
        body = f"{doc.get('title', '')}\n\n{doc['text']}".strip()
        if not dest.exists():
            dest.write_text(body, encoding="utf-8")
        items.append(
            {
                "item_id": f"text:{cid}",
                "path": str(dest),
                "kind": "text",
                "category": "scifact",
                "text": body,
            }
        )
    queries = [
        {
            "query_id": f"q-text-{i:03d}",
            "query": claims[q],
            "kind": "text",
            "relevant_ids": [f"text:{c}" for c in qrels[q]],
        }
        for i, q in enumerate(qids)
    ]
    return items, queries


def build(root: Path, out: Path) -> dict[str, Any]:
    """Materialize media files under ``out`` and return the dataset dictionary."""
    rng = random.Random(SEED)
    items: list[dict] = []
    queries: list[dict] = []
    for builder in (_flickr, _vidore, _msrvtt, _scifact):
        kind_items, kind_queries = builder(root, out, rng)
        items.extend(kind_items)
        queries.extend(kind_queries)
    return {
        "name": "public-bakeoff-v1",
        "seed": SEED,
        "sources": {k: v[0] for k, v in SOURCES.items()},
        "items": items,
        "queries": queries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-root", type=Path, default=PUBLIC_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-fetch", action="store_true")
    args = parser.parse_args(argv)
    if not args.skip_fetch:
        fetch_sources(args.source_root)
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = build(args.source_root, args.out)
    (args.out / "dataset.json").write_text(json.dumps(dataset, indent=1), encoding="utf-8")
    counts: dict[str, int] = {}
    for it in dataset["items"]:
        counts[it["kind"]] = counts.get(it["kind"], 0) + 1
    print(f"items {counts}, queries {len(dataset['queries'])} -> {args.out / 'dataset.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
