"""CPU checks for the launch proof and the balanced assignment analysis."""

import json
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.gdn_kernels import check_gdn_launches, select_gdn_kernel
from evals.omnievie_gdn import COUNTS, orders, paired_ratio, summarize, verify_forward_shapes

GDN = "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"
CONV = "void causal_conv1d_channellast_fwd_kernel<params>()"


def test_fla_precision_requires_fresh_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fla", ModuleType("fla"))
    with pytest.raises(RuntimeError, match="before importing FLA"):
        select_gdn_kernel("fla")


def test_fla_requires_both_cuda_kernels() -> None:
    with pytest.raises(RuntimeError, match="GDN/causal convolution"):
        check_gdn_launches("fla", [GDN, "unrelated_cuda_kernel"])
    assert check_gdn_launches("fla", [GDN, CONV]) == [GDN, CONV]


def test_torch_rejects_empty_trace_and_native_kernel() -> None:
    for kernels in ([], [CONV]):
        with pytest.raises(RuntimeError, match="GDN/causal convolution"):
            check_gdn_launches("torch", kernels)
    assert check_gdn_launches("torch", ["reference_cuda_kernel"]) == []


def test_exact_balanced_abba_assignment() -> None:
    order = orders()
    assert order.count(("torch", "fla", "fla", "torch")) == 4
    assert order.count(("fla", "torch", "torch", "fla")) == 4
    first_fla = {i for i, block in enumerate(order) if block[0] == "fla"}
    stats = paired_ratio([math.log(1.1)] * len(order), first_fla)
    assert stats["throughput_ratio"] == pytest.approx(1.1)
    assert stats["p_value"] == pytest.approx(2 / 70)


def test_no_benchmark_results_cannot_look_successful(tmp_path: Path) -> None:
    assert summarize(tmp_path) == {
        "clean_blocks": 0,
        "planned_blocks": 8,
        "verdict": "inconclusive",
    }


@pytest.mark.parametrize("kind", COUNTS)
def test_forward_shapes_must_cover_entire_workload(kind: str) -> None:
    count = COUNTS[kind] + (1 if kind == "text" else 0)
    with pytest.raises(RuntimeError, match=f"Expected {count} rows"):
        verify_forward_shapes(kind, [(count - 1, 256)], count)
    verify_forward_shapes(kind, [(count, 256)], count)


def test_summary_checks_dispatch_inputs_and_both_arms(tmp_path: Path) -> None:
    sample = {
        kind: {
            "items": count,
            "batches": [[count, 256]],
            "expected_forward_rows": count,
            "seconds": 1.0,
            "vectors": np.eye(64)[:count].tolist(),
            "peak_allocated_mib": 10240,
            "peak_reserved_mib": 11264,
            "telemetry": {"peak_process_vram_mib": 12288},
            "contaminated": False,
        }
        for kind, count in COUNTS.items()
    }
    for block, order in enumerate(orders()):
        block_dir = tmp_path / f"block-{block:02d}"
        block_dir.mkdir()
        for leg, arm in enumerate(order):
            row = {
                "kernel": arm,
                "snapshot": "snapshot",
                "snapshot_sha256": "snapshot-digest",
                "dataset_sha256": "dataset-digest",
                "workload_fingerprints": {kind: ["content"] * n for kind, n in COUNTS.items()},
                "torch": "torch-version",
                "cuda": "cuda-version",
                "gpu": "RTX 5090",
                "packages": {},
                "precision": {"FLA_TRIL_PRECISION": "ieee", "TRITON_F32_DEFAULT": "ieee"},
                "dispatch": {
                    kind: [GDN, CONV] if arm == "fla" else ["torch_kernel"] for kind in COUNTS
                },
                "workloads": sample,
            }
            (block_dir / f"leg-{leg}-{arm}.json").write_text(json.dumps(row))

    assert summarize(tmp_path)["workloads"]["page"]["cosine_gate_passed"]
    example = next((tmp_path / "block-07").glob("*-torch.json"))
    original = example.read_text()
    row = json.loads(original)
    row["dispatch"]["page"] = []
    example.write_text(json.dumps(row))
    with pytest.raises(RuntimeError, match="CUDA dispatch failed"):
        summarize(tmp_path)

    row = json.loads(original)
    row["snapshot_sha256"] = "different-digest"
    example.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="trial inputs or environment changed"):
        summarize(tmp_path)

    count = COUNTS["page"]
    angle = math.acos(0.9992)
    offset = math.sin(angle) * np.eye(64)[-count:]
    reference = math.cos(angle) * np.eye(64)[:count]
    other = next((tmp_path / "block-07").glob("*-fla.json"))
    for path, vectors in ((example, reference + offset), (other, reference - offset)):
        row = json.loads(original if path == example else path.read_text())
        row["workloads"]["page"]["vectors"] = vectors.tolist()
        path.write_text(json.dumps(row))
    page = summarize(tmp_path)["workloads"]["page"]
    assert page["min_mean_vector_cosine"] == pytest.approx(math.cos(2 * angle))
    assert not page["cosine_gate_passed"]
