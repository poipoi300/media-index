"""Catalog geometry with NumPy and optional nonlinear projection engines."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Any

import numpy as np

from media_index.protocol import (
    DeviceRequest,
    DeviceUsed,
    ProtocolError,
    validate_device,
    validate_non_negative_float,
    validate_positive_int,
)

MAX_DENSE_GPU = 25_000
MODALITY_ALIGN_MEAN_FLOOR = 2
MODALITY_ALIGN_MEAN_SHRINKAGE = 4.0
MODALITY_ALIGN_SCALE_FLOOR = 4
MODALITY_ALIGN_SCALE_SHRINKAGE = 12.0
MODALITY_ALIGN_SCALE_MIN = 0.5
MODALITY_ALIGN_SCALE_MAX = 2.0
_SEED = 42


def align_modality_vectors(
    x: np.ndarray,
    kinds: Sequence[str],
    *,
    mean_shrinkage: float = MODALITY_ALIGN_MEAN_SHRINKAGE,
    scale_shrinkage: float = MODALITY_ALIGN_SCALE_SHRINKAGE,
) -> np.ndarray:
    """Align minority media kinds' mean and RMS spread to the dominant kind.

    Removes cross-modal cone offsets (e.g. video vs. image in VL encoders) using
    smooth shrinkage so small kinds ramp gently toward the dominant kind without
    a count cliff, and clamps spread rescaling to ``[0.5, 2.0]`` so a tight burst
    in the dominant kind cannot collapse a diverse minority kind. Returns ``x``
    unchanged when only one kind is present.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2 or not arr.size:
        return arr
    if len(kinds) != len(arr):
        raise ProtocolError("invalid_vectors", "Kinds length must match vector count")
    by_kind: dict[str, list[int]] = {}
    for idx, raw_kind in enumerate(kinds):
        key = str(raw_kind or "other").strip().lower() or "other"
        by_kind.setdefault(key, []).append(idx)
    if len(by_kind) <= 1:
        return arr
    # Deterministic tie-break: largest count, then lexicographically smallest name.
    ref_kind = min(by_kind, key=lambda k: (-len(by_kind[k]), k))
    if not any(
        len(indices) > MODALITY_ALIGN_MEAN_FLOOR for k, indices in by_kind.items() if k != ref_kind
    ):
        return arr

    out = arr.astype(np.float64, copy=True)
    norms = np.linalg.norm(out, axis=1)
    ref_idx = np.asarray([i for i in by_kind[ref_kind] if norms[i] > 1e-12], dtype=np.intp)
    if ref_idx.size == 0:
        return arr
    ref_vecs = out[ref_idx]
    mu_ref = ref_vecs.mean(axis=0)
    rms_ref = float(np.sqrt(np.mean(np.sum((ref_vecs - mu_ref) ** 2, axis=1))))

    for kind, indices in by_kind.items():
        if kind == ref_kind:
            continue
        nz_idx = np.asarray([i for i in indices if norms[i] > 1e-12], dtype=np.intp)
        n_k = int(nz_idx.size)
        if n_k <= MODALITY_ALIGN_MEAN_FLOOR:
            continue
        sub = out[nz_idx]
        mean_shrink = (n_k - MODALITY_ALIGN_MEAN_FLOOR) / (n_k + mean_shrinkage)
        scale_shrink = (
            (n_k - MODALITY_ALIGN_SCALE_FLOOR) / (n_k + scale_shrinkage)
            if n_k > MODALITY_ALIGN_SCALE_FLOOR
            else 0.0
        )
        mu_k = sub.mean(axis=0)
        centered = sub - mu_k
        rms_k = float(np.sqrt(np.mean(np.sum(centered**2, axis=1))))
        if scale_shrink > 0.0 and rms_k > 1e-6 and rms_ref > 1e-6:
            ratio = min(max(rms_ref / rms_k, MODALITY_ALIGN_SCALE_MIN), MODALITY_ALIGN_SCALE_MAX)
            scale = ratio**scale_shrink
        else:
            scale = 1.0
        shifted = mu_ref + (1.0 - mean_shrink) * (mu_k - mu_ref) + centered * scale
        new_norms = np.linalg.norm(shifted, axis=1, keepdims=True)
        valid = new_norms > 1e-12
        normalized = np.where(valid, shifted / np.where(valid, new_norms, 1.0), sub)
        out[nz_idx] = normalized

    return out.astype(np.float32)


def validate_weights(weights: Any) -> dict[str, float]:
    if not isinstance(weights, dict) or not weights:
        raise ProtocolError("invalid_request", "space_weights must be a nonempty object")
    result = {}
    for sid, w in weights.items():
        if not isinstance(sid, str) or not sid.strip():
            raise ProtocolError("invalid_request", "Expected a nonempty space ID")
        result[sid] = validate_non_negative_float(w, "space_weights")
    if not all(result.values()) or not math.isfinite(sum(result.values())):
        raise ProtocolError("invalid_request", "Weights must be positive with a finite total")
    return dict(sorted(result.items()))


def mix_id(weights: dict[str, float]) -> str:
    total = sum(weights.values())
    return "mix:" + "+".join(f"{w / total:.4f}*{sid}" for sid, w in sorted(weights.items()))


def _unit(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ProtocolError("invalid_vectors", "Expected finite nonzero vectors")
    return np.asarray(x / norms)


def mix_space_vectors(
    spaces: Mapping[str, Mapping[str, np.ndarray]], space_weights: dict[str, float]
) -> tuple[str, dict[str, np.ndarray]]:
    """Concatenate unit components so cosine is the weighted mean of cosines."""
    weights = validate_weights(space_weights)
    paths = sorted(set.intersection(*(set(spaces.get(sid, {})) for sid in weights)))
    sid = mix_id(weights)
    if not paths:
        return sid, {}
    total = sum(weights.values())
    parts = []
    for name, w in weights.items():
        try:
            part = np.stack([spaces[name][p] for p in paths]).astype(np.float32, copy=False)
        except ValueError as exc:
            raise ProtocolError("invalid_vectors", f"Inconsistent dimensions in {name}") from exc
        parts.append(_unit(part) * math.sqrt(w / total))
    mixed = _unit(np.concatenate(parts, axis=1))
    return sid, dict(zip(paths, mixed, strict=True))


def _scale(centered: np.ndarray) -> tuple[np.ndarray, float]:
    absolute = np.abs(centered)
    radii = absolute if centered.ndim == 1 else absolute.max(axis=1)
    scale = float(np.quantile(radii, 0.98)) or float(radii.max()) or 1.0
    if not math.isfinite(scale):
        raise ProtocolError("invalid_vectors", "Projection produced non-finite coordinates")
    return np.clip(centered / scale * 12, -12, 12).astype(np.float32), scale


def _svd(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Seeded randomized range finder for tall/wide matrices, exact for small ranks."""
    if min(x.shape) > k + 16:
        omega = np.random.default_rng(_SEED).standard_normal((x.shape[1], k + 16)).astype(x.dtype)
        q = np.linalg.qr(x @ omega, mode="reduced")[0]
        for _ in range(3):
            q = np.linalg.qr(x @ (x.T @ q), mode="reduced")[0]
        x = q.T @ x
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    return s[:k], vt[:k]


def compute_exemplar_axis(
    x: np.ndarray,
    positive_indices: Sequence[int],
    negative_indices: Sequence[int],
    solver: str = "ridge",
    ridge_lambda: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Whiten the centroid contrast in the leading catalog covariance subspace."""
    x = np.asarray(x, dtype=np.float64)
    if solver not in ("ridge", "centroid"):
        raise ProtocolError("invalid_request", "Expected ridge or centroid")
    lam = validate_non_negative_float(ridge_lambda, "ridge_lambda")
    if not lam:
        raise ProtocolError("invalid_request", "ridge_lambda must be positive")
    pos, neg = list(positive_indices), list(negative_indices)
    if not pos or not neg or min(pos + neg) < 0 or max(pos + neg) >= len(x):
        raise ProtocolError("invalid_request", "Both exemplar sets must contain valid indices")
    d = x[pos].mean(0) - x[neg].mean(0)
    if solver == "ridge":
        s, vt = _svd(x - x.mean(0), min(128, len(x) - 1, x.shape[1]))
        ev = s**2 / (len(x) - 1) if len(x) > 1 else s
        # The common 1/lambda factor cancels in the final normalization.
        d -= vt.T @ ((ev / (ev + lam)) * (vt @ d))
    w = _unit(d)
    raw = x @ w
    mean = float(raw.mean())
    scores, scale = _scale(raw - mean)
    return scores, w, mean, scale


def _optional(module: str, package: str) -> Any:
    try:
        return import_module(module)
    except ImportError as exc:
        raise ProtocolError("missing_dependency", f"Install {package} for this projection") from exc


def _affinities(torch: Any, x: Any, perplexity: float) -> Any:
    """Solve row entropies on-device. Cosine distance is half squared unit distance."""
    n = len(x)
    dist = (x @ x.T).neg_().add_(1).clamp_min_(0)
    dist.fill_diagonal_(torch.inf)
    dist.sub_(dist.amin(1, keepdim=True))
    dist.fill_diagonal_(0)
    p = _conditional(torch, dist, perplexity, exclude_self=True)
    return (p + p.T).div_(2 * n)


def _conditional(torch: Any, dist: Any, perplexity: float, *, exclude_self: bool) -> Any:
    n = len(dist)
    lo = dist.new_zeros((n, 1))
    hi = dist.new_full((n, 1), 1e8)
    beta = dist.new_ones((n, 1))
    p = torch.empty_like(dist)
    target = math.log(perplexity)
    for _ in range(40):
        torch.mul(dist, -beta, out=p).exp_()
        if exclude_self:
            p.fill_diagonal_(0)
        z = p.sum(1, keepdim=True)
        entropy = z.log() + beta * (p * dist).sum(1, keepdim=True) / z
        broad = entropy > target
        lo = torch.where(broad, beta, lo)
        hi = torch.where(broad, hi, beta)
        beta = torch.minimum(beta * 2, (lo + hi) * 0.5)
    return p.div_(z)


def _sparse_neighbors(torch: Any, x: Any, perplexity: float, block: int) -> tuple[Any, Any]:
    """Bound CPU memory when neither CUDA nor Barnes-Hut is available."""
    n = len(x)
    k = min(n - 1, int(3 * perplexity + 1))
    if k > 512:
        raise ProtocolError(
            "invalid_request",
            "Use a lower perplexity or install scikit-learn for a larger CPU neighborhood",
        )
    neighbors = torch.empty((n, k), dtype=torch.long)
    distances = x.new_empty((n, k))
    for start in range(0, n, block):
        rows = slice(start, start + block)
        dist = (x[rows] @ x.T).neg_().add_(1).clamp_min_(0)
        dist[:, start:].fill_diagonal_(torch.inf)
        distances[rows], neighbors[rows] = dist.topk(k, largest=False)
    distances.sub_(distances.amin(1, keepdim=True))
    prob = _conditional(torch, distances, perplexity, exclude_self=False)
    return neighbors, prob.div_(2 * n)


def _blocked_gradient(
    torch: Any, y: Any, neighbors: Any, prob: Any, block: int, exaggeration: float
) -> Any:
    """Accumulate both ends of each directed attraction and tile exact repulsion."""
    norms = (y * y).sum(1, keepdim=True)
    attraction = torch.zeros_like(y)
    repulsion = torch.empty_like(y)
    z = y.new_zeros(())
    for start in range(0, len(y), block):
        rows = slice(start, start + block)
        q = torch.addmm(norms[rows], y[rows], y.T, alpha=-2)
        q.add_(norms.T).add_(1).reciprocal_()
        q[:, start:].fill_diagonal_(0)
        z += q.sum()
        indices = neighbors[rows]
        f = prob[rows] * q.gather(1, indices)
        delta = (y[rows, None, :] - y[indices]) * f[:, :, None]
        attraction[rows] += delta.sum(1)
        attraction.index_add_(0, indices.flatten(), delta.reshape(-1, y.shape[1]), alpha=-1)
        q.square_()
        repulsion[rows] = q.sum(1, keepdim=True) * y[rows] - q @ y
    return 4 * (exaggeration * attraction - repulsion / z)


def _torch_tsne(
    torch: Any, x: np.ndarray, init: np.ndarray, perplexity: float, device: str
) -> np.ndarray:
    """Exact Student-t forces via a graph Laplacian, without an N x N x 3 tensor."""
    with torch.inference_mode():
        y = torch.tensor(init, device=device, dtype=torch.float32)
        features = torch.as_tensor(x, device=device)
        block = max(1, 8_000_000 // len(x))
        tiled = device == "cpu" and len(x) > block
        if tiled:
            neighbors, prob = _sparse_neighbors(torch, features, perplexity, block)
        else:
            p = _affinities(torch, features, perplexity)
            q, force = torch.empty_like(p), torch.empty_like(p)
        velocity = torch.zeros_like(y)
        gains = torch.ones_like(y)
        lr = max(len(x) / 48, 50.0)
        for i in range(750):
            exaggeration = 12.0 if i < 250 else 1.0
            if tiled:
                grad = _blocked_gradient(torch, y, neighbors, prob, block, exaggeration)
            else:
                norms = (y * y).sum(1, keepdim=True)
                torch.addmm(norms, y, y.T, alpha=-2, out=q)
                q.add_(norms.T).add_(1).reciprocal_().fill_diagonal_(0)
                # (exaggeration * P - Q) * unnormalized Q
                torch.mul(p, exaggeration, out=force)
                force.addcmul_(q, -q.sum().reciprocal()).mul_(q)
                grad = 4 * (force.sum(1, keepdim=True) * y - force @ y)
            gains = torch.where(grad * velocity < 0, gains + 0.2, gains * 0.8).clamp_min_(0.01)
            velocity.mul_(0.5 if i < 250 else 0.8).addcmul_(gains, grad, value=-lr)
            y.add_(velocity)
            y.sub_(y.mean(0))
        return np.asarray(y.cpu().numpy())


def _tsne(
    x: np.ndarray,
    perplexity: float,
    device: DeviceRequest,
    device_index: int,
    dims: int = 3,
) -> tuple[np.ndarray, DeviceUsed]:
    n = len(x)
    # A uniform distribution over all other samples erases locality on small catalogs.
    perplexity = min(perplexity, max(1.0, (n - 1) / 3))
    _, vt = _svd(x - x.mean(0), dims)
    init = (x - x.mean(0)) @ vt.T
    init = np.pad(init, ((0, 0), (0, dims - init.shape[1])))
    init *= 1e-4 / (float(init.std()) or 1.0)
    if device != "cpu" and n <= MAX_DENSE_GPU:
        try:
            torch = import_module("torch")
        except ImportError:
            torch = None
        if (
            torch is not None
            and torch.cuda.is_available()
            and device_index < torch.cuda.device_count()
        ):
            cuda = f"cuda:{device_index}"
            if torch.cuda.mem_get_info(cuda)[0] >= 16 * n * n + x.nbytes + (512 << 20):
                try:
                    return _torch_tsne(torch, x, init, perplexity, cuda), "gpu"
                except torch.cuda.OutOfMemoryError:
                    pass
    try:
        tsne = import_module("sklearn.manifold").TSNE
    except ImportError:
        torch = _optional("torch", "scikit-learn or torch")
        return _torch_tsne(torch, x, init, perplexity, "cpu"), "cpu"
    model = tsne(
        n_components=dims,
        metric="cosine",
        method="barnes_hut",
        perplexity=perplexity,
        init=init,
        random_state=_SEED,
        # The automatic floor of 50 overshoots the attractive forces in tiny graphs.
        learning_rate=1.0 if n < 16 else "auto",
    )
    return model.fit_transform(x), "cpu"


_DEFAULTS: dict[str, dict[str, Any]] = {
    "tsne_3d": {"perplexity": 30.0},
    "tsne_2d": {"perplexity": 30.0},
    "pca_3d": {},
    "pca_2d": {},
    "umap_3d": {"n_neighbors": 40, "min_dist": 0.25},
    "umap_2d": {"n_neighbors": 40, "min_dist": 0.25},
    "pacmap_3d": {"n_neighbors": 15, "MN_ratio": 0.5, "FP_ratio": 2.0},
    "pacmap_2d": {"n_neighbors": 15, "MN_ratio": 0.5, "FP_ratio": 2.0},
}


def manifold_dims(method: str) -> int:
    """Return the output dimensionality (2 or 3) for a manifold method."""
    if method not in _DEFAULTS:
        raise ProtocolError("invalid_request", "Unknown manifold method")
    return 2 if method.endswith("_2d") else 3


def projection_params(method: str, params: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(method, str) or method not in _DEFAULTS:
        raise ProtocolError("invalid_request", "Unknown manifold method")
    defaults = _DEFAULTS[method]
    if params is not None and (not isinstance(params, dict) or params.keys() - defaults.keys()):
        raise ProtocolError("invalid_request", f"Unsupported parameters for {method}")
    result = defaults | (params or {})
    for key, value in result.items():
        if key == "n_neighbors":
            result[key] = validate_positive_int(value, key)
            if value < 2:
                raise ProtocolError("invalid_request", "n_neighbors must be >= 2")
        else:
            v = validate_non_negative_float(value, key)
            if (
                (key == "min_dist" and v > 1)
                or (key == "perplexity" and v < 1)
                or (key.endswith("_ratio") and not 0 < v <= 100)
            ):
                raise ProtocolError("invalid_request", f"Invalid {key}")
            result[key] = v
    return result


def project_manifold(
    x: np.ndarray,
    method: str = "tsne_3d",
    params: dict[str, Any] | None = None,
    device: DeviceRequest = "auto",
    *,
    device_index: int = 0,
) -> tuple[np.ndarray, float, DeviceUsed]:
    """Return centered, p98-scaled 2D or 3D coordinates, original scale and fit device."""
    opts = projection_params(method, params)
    dims = manifold_dims(method)
    validate_device(device)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ProtocolError("invalid_vectors", "Expected a nonempty finite matrix")
    used: DeviceUsed = "cpu"
    family = method.rsplit("_", 1)[0]
    if family in ("pca", "tsne") and np.all(x == x[0]):
        return np.zeros((len(x), dims), dtype=np.float32), 1.0, "cpu"
    if family == "pca" or (family == "tsne" and len(x) < 3):
        u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
        coords = u[:, :dims] * s[:dims]
        coords = np.pad(coords, ((0, 0), (0, dims - coords.shape[1])))
    elif family == "tsne":
        coords, used = _tsne(_unit(x), opts["perplexity"], device, device_index, dims=dims)
    else:
        package = "umap-learn" if family == "umap" else "pacmap"
        module = _optional("umap" if family == "umap" else "pacmap", package)
        if min(x.shape) < dims or len(x) < (dims + 1 if family == "umap" else 8):
            raise ProtocolError("invalid_request", f"Too few samples or dimensions for {method}")
        opts["n_neighbors"] = min(opts["n_neighbors"], len(x) - 1)
        try:
            if family == "umap":
                if "init_rescale" in inspect.signature(module.UMAP).parameters:
                    opts["init_rescale"] = "isotropic"
                    if "compatibility_layout" in inspect.signature(module.UMAP).parameters:
                        opts["compatibility_layout"] = False
                model = module.UMAP(
                    n_components=dims, metric="cosine", random_state=_SEED, init="pca", **opts
                )
                coords = model.fit_transform(x)
            else:
                model = module.PaCMAP(n_components=dims, random_state=_SEED, apply_pca=True, **opts)
                coords = model.fit_transform(x.copy(), init="pca")
        except ImportError as exc:
            raise ProtocolError("missing_dependency", f"{package}: {exc}") from exc
        except ValueError as exc:
            raise ProtocolError("invalid_request", str(exc)) from exc
    scaled, scale = _scale(coords - coords.mean(0))
    return scaled, scale, used
