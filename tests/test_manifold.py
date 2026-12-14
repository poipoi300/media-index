"""Numerical invariants for layout projections and image axes."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from media_index.manifold import (
    align_modality_vectors,
    compute_exemplar_axis,
    manifold_dims,
    mix_space_vectors,
    project_manifold,
)
from media_index.protocol import DeviceRequest, ProtocolError


def test_weighted_cosine_and_intersection() -> None:
    a = {"z": np.array([0, 2]), "a": np.array([3, 0]), "b": np.ones(2)}
    b = {"z": np.array([5]), "a": np.array([1])}
    sid, mixed = mix_space_vectors({"b": b, "a": a}, {"b": 3, "a": 1})
    assert sid == "mix:0.2500*a+0.7500*b"
    assert list(mixed) == ["a", "z"]
    np.testing.assert_allclose(mixed["a"], [0.5, 0, np.sqrt(0.75)])
    assert mixed["a"] @ mixed["z"] == pytest.approx(0.75)
    for weight in (0, -1, float("inf"), float("nan"), True):
        with pytest.raises(ProtocolError):
            mix_space_vectors({"b": b}, {"b": weight})


def test_ridge_matches_direct_solve() -> None:
    x = np.random.default_rng(12).normal(size=(52, 17))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    scores, w, mu, scale = compute_exemplar_axis(x, [0, 1], [3])
    expected = np.linalg.solve(np.cov(x.T) + 0.08 * np.eye(17), x[:2].mean(0) - x[3])
    np.testing.assert_allclose(w, expected / np.linalg.norm(expected), atol=1e-6)
    assert mu == pytest.approx((x @ w).mean(), abs=1e-7)
    assert scale == pytest.approx(np.quantile(abs(x @ w - mu), 0.98))
    np.testing.assert_allclose(scores, np.clip((x @ w - mu) * 12 / scale, -12, 12), atol=1e-5)


def test_pca_scale_and_small_catalog() -> None:
    x = np.random.default_rng(4).normal(size=(100, 6))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    coords, scale, used = project_manifold(x, method="pca_3d")
    assert used == "cpu" and coords.shape == (100, 3)
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    assert scale == pytest.approx(np.quantile(abs(u[:, :3] * s[:3]).max(1), 0.98))
    assert np.max(abs(coords)) == 12
    small, _, _ = project_manifold(np.ones((1, 2)), method="pca_3d")
    np.testing.assert_array_equal(small, np.zeros((1, 3)))


@pytest.mark.parametrize(
    "method", ["umap_3d", "pacmap_3d", "tsne_3d", "umap_2d", "pacmap_2d", "tsne_2d"]
)
def test_optional_engines_report_dependencies(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(module: str) -> None:
        raise ImportError(module)

    monkeypatch.setattr("media_index.manifold.import_module", missing)
    with pytest.raises(ProtocolError) as exc:
        project_manifold(np.eye(8), method)
    assert exc.value.code == "missing_dependency"


def test_torch_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    torch = pytest.importorskip("torch")

    def torch_only(module: str) -> object:
        if module != "torch":
            raise ImportError(module)
        return importlib.import_module(module)

    monkeypatch.setattr("media_index.manifold.import_module", torch_only)
    rng = np.random.default_rng(7)
    x = rng.normal(scale=0.05, size=(30, 12)).astype(np.float32)
    labels = np.arange(len(x)) // 10
    x[np.arange(len(x)), labels] += 1
    coords, _, device = project_manifold(x, device="cpu")
    assert torch.isfinite(torch.from_numpy(coords)).all() and device == "cpu"
    distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert np.mean(labels[distances.argmin(axis=1)] == labels) > 0.8


def test_duplicate_pca_has_no_artificial_separation() -> None:
    x = np.tile(np.random.default_rng(3).normal(size=64), (3, 1))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    coords, _, _ = project_manifold(x, "pca_3d")
    np.testing.assert_array_equal(coords, 0)


@pytest.mark.parametrize(("n", "device"), [(20, "cpu"), (25_001, "gpu")])
def test_sparse_fallback_skips_cuda(
    n: int, device: DeviceRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    class TSNE:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs["metric"] == "cosine" and kwargs["method"] == "barnes_hut"
            assert kwargs["n_components"] == 3 and kwargs["random_state"] == 42
            assert kwargs["perplexity"] == min(30, (n - 1) / 3)
            self.init: np.ndarray = kwargs["init"]
            assert self.init.std() == pytest.approx(1e-4)

        def fit_transform(self, x: np.ndarray) -> np.ndarray:
            return self.init

    def only_sklearn(name: str) -> object:
        assert name == "sklearn.manifold"
        return SimpleNamespace(TSNE=TSNE)

    monkeypatch.setattr("media_index.manifold.import_module", only_sklearn)
    x = np.random.default_rng(42).normal(size=(n, 5))
    assert project_manifold(x, device=device)[2] == "cpu"


def test_low_rank_whitening_uses_whole_catalog() -> None:
    rng = np.random.default_rng(12)
    x = rng.normal(size=(240, 8)) @ rng.normal(size=(8, 150))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    _, w, _, _ = compute_exemplar_axis(x, [0], [1])
    expected = np.linalg.solve(np.cov(x.T) + 0.08 * np.eye(x.shape[1]), x[0] - x[1])
    np.testing.assert_allclose(w, expected / np.linalg.norm(expected), atol=1e-6)


def test_tiled_cpu_forces_agree_with_dense_for_all_neighbors() -> None:
    from media_index.manifold import _affinities, _blocked_gradient, _sparse_neighbors

    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(21)
    x = torch.tensor(rng.normal(size=(20, 8)))
    x /= x.norm(dim=1, keepdim=True)
    y = torch.tensor(rng.normal(size=(20, 3)))
    p = _affinities(torch, x, 7.0)
    q = (1 + torch.cdist(y, y) ** 2).reciprocal().fill_diagonal_(0)
    f = (p * 12 - q / q.sum()) * q
    expected = 4 * (f.sum(1, keepdim=True) * y - f @ y)
    neighbors, prob = _sparse_neighbors(torch, x, 7.0, 6)
    actual = _blocked_gradient(torch, y, neighbors, prob, 6, 12.0)
    torch.testing.assert_close(actual, expected)


def test_sklearn_retains_tiny_pairs() -> None:
    pytest.importorskip("sklearn.manifold")
    x = np.random.default_rng(0).normal(scale=0.05, size=(6, 12))
    labels = np.arange(6) // 2
    x[np.arange(6), labels] += 1
    coords, _, _ = project_manifold(x, device="cpu")
    distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    np.testing.assert_array_equal(labels[distances.argmin(axis=1)], labels)


def test_large_cpu_neighborhood_fails_before_allocation() -> None:
    from media_index.manifold import _sparse_neighbors

    with pytest.raises(ProtocolError, match="perplexity"):
        _sparse_neighbors(None, range(3000), 1000, 256)


def test_2d_manifold_shapes_and_torch_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    assert manifold_dims("tsne_2d") == 2 and manifold_dims("tsne_3d") == 3
    with pytest.raises(ProtocolError):
        manifold_dims("tsne_4d")

    rng = np.random.default_rng(11)
    x = rng.normal(scale=0.05, size=(24, 10)).astype(np.float32)
    labels = np.arange(len(x)) // 8
    x[np.arange(len(x)), labels] += 1
    coords_pca, _, _ = project_manifold(x, method="pca_2d")
    assert coords_pca.shape == (24, 2)
    small, _, _ = project_manifold(np.ones((2, 4), dtype=np.float32), method="tsne_2d")
    np.testing.assert_array_equal(small, np.zeros((2, 2)))

    torch = pytest.importorskip("torch")

    def torch_only(module: str) -> object:
        if module != "torch":
            raise ImportError(module)
        return importlib.import_module(module)

    monkeypatch.setattr("media_index.manifold.import_module", torch_only)
    coords, _, device = project_manifold(x, method="tsne_2d", device="cpu")
    assert coords.shape == (24, 2) and device == "cpu"
    assert torch.isfinite(torch.from_numpy(coords)).all()
    distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert np.mean(labels[distances.argmin(axis=1)] == labels) > 0.8

    # Tiled CPU gradient also matches dense exact forces in 2D.
    from media_index.manifold import _affinities, _blocked_gradient, _sparse_neighbors

    tx = torch.tensor(x[:20], dtype=torch.float64)
    tx /= tx.norm(dim=1, keepdim=True)
    ty = torch.tensor(rng.normal(size=(20, 2)), dtype=torch.float64)
    p = _affinities(torch, tx, 7.0)
    q = (1 + torch.cdist(ty, ty) ** 2).reciprocal().fill_diagonal_(0)
    f = (p * 12 - q / q.sum()) * q
    expected = 4 * (f.sum(1, keepdim=True) * ty - f @ ty)
    neighbors, prob = _sparse_neighbors(torch, tx, 7.0, 6)
    actual = _blocked_gradient(torch, ty, neighbors, prob, 6, 12.0)
    torch.testing.assert_close(actual, expected)


def test_align_modality_vectors_removes_cone_offset_and_clamps_spread() -> None:
    rng = np.random.default_rng(9)
    # Single-kind catalog is returned untouched.
    single = rng.normal(size=(20, 8)).astype(np.float32)
    single /= np.linalg.norm(single, axis=1, keepdims=True)
    np.testing.assert_array_equal(align_modality_vectors(single, ["image"] * 20), single)

    # Minority group of <= 2 items is left untouched (smooth floor).
    kinds_tiny = ["image"] * 18 + ["video"] * 2
    np.testing.assert_array_equal(align_modality_vectors(single, kinds_tiny), single)

    # Smooth ramp: no jump between 7 and 8 minority items.
    imgs = rng.normal(scale=0.15, size=(120, 16))
    imgs[:, 0] += 1.0
    imgs /= np.linalg.norm(imgs, axis=1, keepdims=True)

    vids = rng.normal(scale=0.04, size=(40, 16))
    vids[:, 1] += 1.0
    vids /= np.linalg.norm(vids, axis=1, keepdims=True)

    gap7 = float(
        np.linalg.norm(
            imgs.mean(0)
            - align_modality_vectors(
                np.vstack([imgs, vids[:7]]).astype(np.float32), ["image"] * 120 + ["video"] * 7
            )[120:].mean(0)
        )
    )
    gap8 = float(
        np.linalg.norm(
            imgs.mean(0)
            - align_modality_vectors(
                np.vstack([imgs, vids[:8]]).astype(np.float32), ["image"] * 120 + ["video"] * 8
            )[120:].mean(0)
        )
    )
    assert abs(gap7 - gap8) < 0.15

    # Include a zero-norm video row to confirm safe handling.
    vids[0] = 0.0
    mixed = np.vstack([imgs, vids]).astype(np.float32)
    kinds = ["image"] * len(imgs) + ["video"] * len(vids)
    aligned = align_modality_vectors(mixed, kinds)

    # Images (reference kind) stay identical; zero row stays zero.
    np.testing.assert_allclose(aligned[: len(imgs)], imgs, atol=1e-6)
    np.testing.assert_array_equal(aligned[len(imgs)], 0.0)

    # Aligned videos are unit-normalized and much closer to the image cone.
    v_aligned = aligned[len(imgs) + 1 :]
    np.testing.assert_allclose(np.linalg.norm(v_aligned, axis=1), 1.0, atol=1e-5)
    raw_gap = float(np.linalg.norm(imgs.mean(0) - vids[1:].mean(0)))
    aligned_gap = float(np.linalg.norm(imgs.mean(0) - v_aligned.mean(0)))
    assert aligned_gap < raw_gap * 0.5

    # Near-duplicate burst in dominant kind must not collapse diverse minority videos.
    burst = rng.normal(scale=0.005, size=(50, 16))
    burst[:, 0] += 1.0
    burst /= np.linalg.norm(burst, axis=1, keepdims=True)
    diverse_vids = rng.normal(scale=0.45, size=(49, 16))
    diverse_vids[:, 1] += 1.0
    diverse_vids /= np.linalg.norm(diverse_vids, axis=1, keepdims=True)
    aligned_burst = align_modality_vectors(
        np.vstack([burst, diverse_vids]).astype(np.float32), ["image"] * 50 + ["video"] * 49
    )
    v_sub = aligned_burst[50:]
    cos_mat = v_sub @ v_sub.T
    off_diag = cos_mat[~np.eye(len(v_sub), dtype=bool)]
    assert float(off_diag.mean()) < 0.85
