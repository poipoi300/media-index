"""4-way Spatial Renderer 3D PCA layout gate for ``media-index#2`` on real model outputs.

Variants (decision rule pre-registered in ``evals/README.md``):

1. OmniEVIE-4B 64D ``mu_avg`` (normalized mean of the ST-HAC int8 centroids),
2. OmniEVIE-4B mean-pooled full 2048D token vectors (a second pass with ``head_dim=2048``),
3. MUVERA FDE of the OmniEVIE-4B centroids,
4. WeMM-Embedding-4B single vectors (the reference); Qwen3-VL-Embedding-2B and
   Ovis-Omni-Embedding-3B are reported for information.

Layout quality is leave-one-out 5-NN label agreement in the renderer's deterministic 3D PCA
(rows L2-normalized, fitted on the whole set). Label sets:

- ``imagenette-val`` / ``imagenette-test``: 500 + 500 imagenette2-320 photos, 10 classes;
- ``msrvtt``: the 300 bakeoff MSR-VTT clips, 20 categories;
- ``mixed``: 100 photos, 100 CS pages, 100 HR pages, 100 SciFact abstracts and the 300
  clips, labelled by source (clips by category).

Bakeoff representations are reused from ``run_bakeoff.py``; only imagenette and the
2048D pass are encoded here, one model at a time, checkpointed on a time budget.

    python evals/pca_gate.py --bakeoff-dataset .../dataset.json \\
        --bakeoff-run-dir ~/.cache/media-index/evals/runs/public-bakeoff-v1 \\
        --run-dir ~/.cache/media-index/evals/runs/pca-gate-v1 \\
        --report evals/results/pca_gate_v1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
for p in (str(_HERE), str(_REPO), str(_REPO / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from multimodal_eval import knn_correct_3d, pca_3d_project  # noqa: E402

from media_index.multivector import muvera_fde  # noqa: E402

SEED = 20261204
TOLERANCE = 0.02
K = 5
N_BOOT = 10_000
MIXED_PER_SOURCE = 100
OMNI_VARIANTS = ("omnievie_64d_mu_avg", "omnievie_mean_2048d", "omnievie_muvera_fde")
REFERENCE = "wemm-4b"
INFO_MODELS = ("qwen3-vl-2b", "ovis-omni-3b")


# --------------------------------------------------------------------------- label sets


def imagenette_items() -> dict[str, list[dict[str, Any]]]:
    from image_layout_eval import load_dataset_splits

    _, val, test = load_dataset_splits(dataset_dir=None)
    return {
        f"imagenette-{name}": [
            {
                "item_id": f"imagenette:{name}:{s.key}",
                "path": str(s.path),
                "kind": "image",
                "label": s.class_name,
            }
            for s in split.samples
        ]
        for name, split in (("val", val), ("test", test))
    }


def bakeoff_items(dataset: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(SEED)
    by_source: dict[str, list[dict[str, Any]]] = {}
    for it in dataset["items"]:
        source = it["category"] if it["kind"] == "page" else it["kind"]
        by_source.setdefault(source, []).append(it)
    videos = [{**it, "label": it["category"]} for it in by_source.pop("video")]
    mixed = list(videos)
    for source in sorted(by_source):
        pool = sorted(by_source[source], key=lambda it: it["item_id"])
        mixed += [{**it, "label": source} for it in rng.sample(pool, MIXED_PER_SOURCE)]
    return {"msrvtt": videos, "mixed": mixed}


# --------------------------------------------------------------------------- 2048D mean pass


class OmniEVIEMeanHighD:
    """Mean of the unit-normalized 2048D OmniEVIE token vectors of one item."""

    name = "omnievie-4b-mean2048"
    model_id = "tencent/OmniEVIE-4B"
    representation = "single_vector"
    chunk_size = 16

    def __init__(self) -> None:
        from bakeoff_encoders import LiveEncoder

        self._driver = LiveEncoder()
        self._driver.encode_chunk = self.encode_chunk  # type: ignore[method-assign]
        self._driver.chunk_size = self.chunk_size
        self.backend: Any = None

    def load(self) -> None:
        from media_index.omnievie_backend import OmniEVIE4BBackend

        self.backend = OmniEVIE4BBackend(head_dim=2048, max_batch_size=8)
        self.backend._ensure_loaded("gpu")

    def unload(self) -> None:
        from bakeoff_encoders import free_cuda

        self.backend.unload_gpu()
        self.backend = None
        free_cuda()

    @staticmethod
    def _mean(tokens: Any) -> np.ndarray:
        import torch.nn.functional as F

        v = F.normalize(tokens.float(), dim=-1).mean(dim=0)
        return F.normalize(v, dim=0).cpu().numpy().astype(np.float32)

    def encode_chunk(self, kind: str, inputs: list[Any]) -> list[np.ndarray]:
        import torch

        if kind in ("image", "page"):
            pairs = self.backend._image_token_batches(inputs, device="gpu")
            return [self._mean(tokens) for tokens, _ in pairs]
        if kind == "video":
            model = self.backend._ensure_loaded("gpu")
            out = []
            for frames, _, times in inputs:
                grouped: dict[int, list[Any]] = {}
                for frame, t in zip(frames, times, strict=True):
                    grouped.setdefault(int(t // 60.0), []).append(frame)
                parts = [model.video_tokens(grouped[k])[0] for k in sorted(grouped)]
                out.append(self._mean(torch.cat(parts)))
            return out
        return [self._mean(torch.from_numpy(t)) for t in self.backend.text_token_vectors(inputs)]

    def encode_kind(self, *args: Any, **kwargs: Any) -> Any:
        return self._driver.encode_kind(*args, **kwargs)


# --------------------------------------------------------------------------- encoding


def encode_sets(
    model: str, sets: dict[str, list[dict[str, Any]]], run_dir: Path, checkpoint_every: float
) -> None:
    from bakeoff_encoders import make_encoder
    from run_bakeoff import load_reps, save_reps

    enc: Any = OmniEVIEMeanHighD() if model == "omnievie-4b-mean2048" else make_encoder(model)
    single = enc.representation == "single_vector"
    mdir = run_dir / model
    mdir.mkdir(parents=True, exist_ok=True)
    todo = {}
    for set_name, items in sets.items():
        ckpt = mdir / f"reps-{set_name}.npz"
        done = load_reps(ckpt, single_vector=single)
        if any(it["item_id"] not in done for it in items):
            todo[set_name] = (items, ckpt, done)
    if not todo:
        return
    enc.load()
    try:
        for set_name, (items, ckpt, done) in todo.items():
            for kind in ("image", "page", "video", "text"):
                kind_items = [it for it in items if it["kind"] == kind]
                if not kind_items:
                    continue
                stats = enc.encode_kind(
                    kind,
                    kind_items,
                    done,
                    checkpoint=lambda d, p=ckpt: save_reps(p, d),
                    checkpoint_every_s=checkpoint_every,
                )
                print(
                    f"[{model}] {set_name}/{kind}: {len(done)} done, errors {stats.errors}",
                    flush=True,
                )
    finally:
        enc.unload()


def representations(
    set_name: str, items: list[dict[str, Any]], run_dir: Path, bakeoff_run_dir: Path
) -> dict[str, np.ndarray]:
    """Stack every variant's matrix for one label set, in ``items`` order."""
    from run_bakeoff import load_reps

    def reps(model: str, single: bool) -> dict[str, np.ndarray]:
        # Item ids are unique across label sets, so every checkpoint of the model can be merged.
        found: dict[str, np.ndarray] = {}
        for root in (bakeoff_run_dir, run_dir):
            for path in sorted((root / model).glob("reps-*.npz")):
                found.update(load_reps(path, single_vector=single))
        missing = [it["item_id"] for it in items if it["item_id"] not in found]
        if missing:
            raise RuntimeError(f"{model}/{set_name}: {len(missing)} items not encoded")
        return found

    centroids = reps("omnievie-4b", single=False)
    cents = [centroids[it["item_id"]].astype(np.float32) / 127.0 for it in items]
    mu = np.stack([c.mean(axis=0) / max(np.linalg.norm(c.mean(axis=0)), 1e-12) for c in cents])
    out = {
        "omnievie_64d_mu_avg": mu,
        "omnievie_mean_2048d": np.stack(
            [reps("omnievie-4b-mean2048", single=True)[it["item_id"]] for it in items]
        ),
        "omnievie_muvera_fde": np.stack(
            [muvera_fde(c, num_repetitions=4, num_simhash_bits=4) for c in cents]
        ),
    }
    for model in (REFERENCE, *INFO_MODELS):
        found = reps(model, single=True)
        out[model] = np.stack([found[it["item_id"]] for it in items])
    return out


# --------------------------------------------------------------------------- scoring


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, *, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    diff = a.astype(np.float64) - b.astype(np.float64)
    idx = rng.integers(0, diff.size, size=(N_BOOT, diff.size))
    boots = diff[idx].mean(axis=1)
    return {
        "diff": float(diff.mean()),
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
    }


def score_set(labels: Sequence[str], mats: dict[str, np.ndarray]) -> dict[str, Any]:
    correct = {name: knn_correct_3d(pca_3d_project(m), labels, k=K) for name, m in mats.items()}
    purity = {name: float(c.mean()) for name, c in correct.items()}
    best = max(OMNI_VARIANTS, key=lambda v: (purity[v], v))
    return {
        "n": len(labels),
        "num_labels": len(set(labels)),
        "majority_rate": max(labels.count(lbl) for lbl in set(labels)) / len(labels),
        "purity": purity,
        "dims": {name: int(m.shape[1]) for name, m in mats.items()},
        "vs_reference": {
            name: paired_bootstrap_diff(correct[name], correct[REFERENCE])
            for name in mats
            if name != REFERENCE
        },
        "best_omnievie_variant": best,
        "passes": purity[best] + TOLERANCE >= purity[REFERENCE],
    }


def render_markdown(report: dict[str, Any]) -> str:
    sets = report["sets"]
    names = [*OMNI_VARIANTS, REFERENCE, *INFO_MODELS]
    lines = [
        "# Spatial Renderer 3D PCA layout gate (`media-index#2`)",
        "",
        f"Leave-one-out {K}-NN label agreement in the renderer's 3D PCA (rows L2-normalized, "
        "fitted on the whole set). OmniEVIE alone passes a set when its best variant is within "
        f"{TOLERANCE} of WeMM-Embedding-4B. 95% CIs are paired bootstrap ({N_BOOT:,} resamples "
        "of items) of the difference to WeMM.",
        "",
        "| Variant | "
        + " | ".join(f"{s} (n={v['n']}, {v['num_labels']} labels)" for s, v in sets.items())
        + " |",
        "|---|" + "---:|" * len(sets),
    ]
    for name in names:
        cells = []
        for v in sets.values():
            cell = f"{v['purity'][name]:.3f}"
            if name != REFERENCE:
                d = v["vs_reference"][name]
                cell += f" ({d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}])"
            cells.append(cell)
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines += ["", "| Set | Best OmniEVIE variant | Passes |", "|---|---|---|"]
    lines += [
        f"| {s} | `{v['best_omnievie_variant']}` | {'yes' if v['passes'] else 'no'} |"
        for s, v in sets.items()
    ]
    lines += ["", f"**Decision: `{report['decision']}`**", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bakeoff-dataset", type=Path, required=True)
    parser.add_argument("--bakeoff-run-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-every", type=float, default=120.0)
    parser.add_argument("--gdn-kernel", choices=("torch", "fla"), default="torch")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.gdn_kernel == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]

    dataset = json.loads(args.bakeoff_dataset.read_text(encoding="utf-8"))
    photo_sets = imagenette_items()
    corpus_sets = bakeoff_items(dataset)
    all_sets = {**photo_sets, **corpus_sets}
    if args.report is None:
        for model in ("omnievie-4b", REFERENCE, *INFO_MODELS):
            encode_sets(model, photo_sets, args.run_dir, args.checkpoint_every)
        # ``msrvtt`` is a subset of ``mixed``: encode the 2048D pass once per item.
        encode_sets(
            "omnievie-4b-mean2048",
            {**photo_sets, "mixed": corpus_sets["mixed"]},
            args.run_dir,
            args.checkpoint_every,
        )
        return 0

    report: dict[str, Any] = {"seed": SEED, "k": K, "tolerance": TOLERANCE, "sets": {}}
    for set_name, items in all_sets.items():
        mats = representations(set_name, items, args.run_dir, args.bakeoff_run_dir)
        report["sets"][set_name] = score_set([it["label"] for it in items], mats)
    report["decision"] = (
        "single_model_omnievie"
        if all(v["passes"] for v in report["sets"].values())
        else "hybrid_omnievie_plus_single_vector"
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.with_suffix(".json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    args.report.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
