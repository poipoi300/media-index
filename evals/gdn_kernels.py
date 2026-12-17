"""Select and verify Qwen3.5 prefill kernels in a fresh evaluation process."""

from __future__ import annotations

import importlib
import inspect
import os
import sys
from collections.abc import Callable
from typing import Literal

GdnKernel = Literal["torch", "fla"]
GDN_PRECISION_ENV = {"FLA_TRIL_PRECISION": "ieee", "TRITON_F32_DEFAULT": "ieee"}
_QWEN = "transformers.models.qwen3_5.modeling_qwen3_5"
_PREFILL = (
    ("torch_chunk_gated_delta_rule", "fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
    ("causal_conv1d_fn", "causal_conv1d", "causal_conv1d_fn"),
)
_CUDA_MARKERS = (
    ("chunk_gated_delta_rule_fwd_kernel",),
    ("causal_conv1d_fwd_kernel", "causal_conv1d_channellast_fwd_kernel"),
)


def select_gdn_kernel(mode: GdnKernel) -> None:
    """Configure local-only dispatch before Transformers freezes its Qwen3.5 kernels."""
    if _QWEN in sys.modules:
        raise RuntimeError("Select the GDN kernel before importing Qwen3.5 in a fresh process")
    if mode == "fla" and sys.modules.get("fla") is not None:
        raise RuntimeError("Select the GDN kernel before importing FLA in a fresh process")
    os.environ["USE_HUB_KERNELS"] = "NO"
    if mode == "torch":
        sys.modules["fla"] = None  # type: ignore[assignment]
        sys.modules["causal_conv1d"] = None  # type: ignore[assignment]
    else:
        # The package defaults miss OmniEVIE's FP32 batch parity and BF16 DK-row gates.
        for name, value in GDN_PRECISION_ENV.items():
            os.environ.setdefault(name, value)

    try:
        native = (
            [getattr(importlib.import_module(package), name) for _, package, name in _PREFILL]
            if mode == "fla"
            else []
        )
    except (ImportError, OSError, AttributeError) as exc:
        raise RuntimeError("FLA mode requires working fla and causal-conv1d packages") from exc

    hub_kernels = importlib.import_module("transformers.integrations.hub_kernels")
    if hub_kernels._kernels_enabled:
        raise RuntimeError("Set USE_HUB_KERNELS=NO before importing Transformers")
    qwen = importlib.import_module(_QWEN)
    if hasattr(qwen, "is_fast_path_available"):
        # Before the hub-kernel decorator, layers selected these optional module globals.
        actual = [qwen.chunk_gated_delta_rule, qwen.causal_conv1d_fn]
        expected = native if mode == "fla" else [None, None]
        if actual != expected:
            raise RuntimeError(f"Qwen3.5 did not resolve to the requested {mode} kernels")
        return
    for i, (attr, _, _) in enumerate(_PREFILL):
        wrapped = getattr(qwen, attr)
        # Transformers resolves local implementations when it imports the modeling module.
        implementation = inspect.getclosurevars(wrapped).nonlocals.get("implementation")
        required = native[i] if mode == "fla" else inspect.unwrap(wrapped)
        if implementation is not required:
            raise RuntimeError(f"Qwen3.5 {attr} did not resolve to the requested {mode} kernel")


def verify_gdn_launches[T](mode: GdnKernel, forward: Callable[[], T]) -> tuple[T, list[str]]:
    """Verify the CUDA events of a real forward outside the timed measurement."""
    import torch  # type: ignore[import-not-found]

    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        result = forward()
        torch.cuda.synchronize()
    kernels = sorted({event.name for event in profile.events() if event.device_type.name == "CUDA"})
    check_gdn_launches(mode, kernels)
    return result, kernels


def check_gdn_launches(mode: GdnKernel, kernels: list[str]) -> list[str]:
    hits = [
        {name for name in kernels if any(marker in name for marker in group)}
        for group in _CUDA_MARKERS
    ]
    found = [bool(group) for group in hits]
    if not kernels or found != [mode == "fla"] * len(_CUDA_MARKERS):
        raise RuntimeError(f"{mode} CUDA dispatch failed. GDN/causal convolution launches: {found}")
    return sorted(set().union(*hits))
