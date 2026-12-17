"""CPU tests for the OmniEVIE record packing, gated noise-floor MaxSim and length batching.

The real-weight GPU checks live in ``tests/test_omnievie_gpu.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from media_index.multivector import (
    DEFAULT_MAX_CENTROIDS,
    OMNIEVIE_NOISE_BETA,
    OMNIEVIE_NOISE_THETA,
    ThreeStageMultiVectorIndex,
    gated_noise_floor_maxsim,
    l2_normalize_rows,
    record_from_unit_vectors,
)
from media_index.omnievie_backend import (
    OMNIEVIE_BASE_VRAM_MIB,
    OMNIEVIE_VISUAL_MIB_PER_TOKEN,
    OmniEVIE4BBackend,
    _length_sorted_batches,
    image_batch_token_budget,
)


def _unit(rng: np.random.Generator, n: int, d: int = 64) -> np.ndarray:
    return l2_normalize_rows(rng.standard_normal((n, d)).astype(np.float32))


def _official_score(q: np.ndarray, w: np.ndarray, d: np.ndarray) -> float:
    """Official OmniEVIE stage-3 score: sum_l w_l * boost(max_k <q_l, d_k>)."""
    best = (q @ d.T).max(axis=1)
    boosted = best + OMNIEVIE_NOISE_BETA * np.maximum(best - OMNIEVIE_NOISE_THETA, 0.0)
    return float(w @ boosted)


def test_record_from_unit_vectors_matches_official_packing() -> None:
    vecs = _unit(np.random.default_rng(0), 37)
    rec = record_from_unit_vectors(vecs)
    expected_codes = np.clip(np.rint(vecs * 127.0), -127, 127).astype(np.int8)
    np.testing.assert_array_equal(rec.centroids_i8, expected_codes)
    np.testing.assert_array_equal(
        rec.signs_packed, np.packbits((expected_codes > 0).astype(np.uint8), axis=1)
    )
    mean = vecs.mean(axis=0)
    np.testing.assert_allclose(rec.mean_f32, mean / np.linalg.norm(mean), atol=1e-6)


def test_record_from_unit_vectors_rejects_empty_and_over_budget() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        record_from_unit_vectors(np.zeros((0, 64), dtype=np.float32))
    with pytest.raises(ValueError, match="budget"):
        record_from_unit_vectors(_unit(np.random.default_rng(1), DEFAULT_MAX_CENTROIDS + 1))


def test_gated_maxsim_is_official_score_over_a_per_query_constant() -> None:
    rng = np.random.default_rng(2)
    q = _unit(rng, 9)
    w = rng.uniform(0.1, 2.0, 9).astype(np.float32)
    docs = [_unit(rng, int(rng.integers(1, 40))) for _ in range(25)]
    docs.append(np.vstack([q[:5], _unit(rng, 3)]))  # strong partial match scores high
    ours = [gated_noise_floor_maxsim(q, w, d) for d in docs]
    official = [_official_score(q, w, d) for d in docs]
    scale = float(w.sum()) * (1.0 + OMNIEVIE_NOISE_BETA * (1.0 - OMNIEVIE_NOISE_THETA))
    np.testing.assert_allclose(ours, np.clip(np.array(official) / scale, 0.0, 1.0), rtol=1e-5)
    assert np.argsort(ours, kind="stable").tolist() == np.argsort(official, kind="stable").tolist()


def test_gated_maxsim_bounds() -> None:
    rng = np.random.default_rng(3)
    q = _unit(rng, 4)
    w = np.ones(4, dtype=np.float32)
    assert gated_noise_floor_maxsim(q, w, q) == pytest.approx(1.0, abs=1e-6)
    eye = np.eye(64, dtype=np.float32)[:4]
    opposite = -eye.sum(axis=0, keepdims=True) / 2.0  # every query token at cosine -0.5
    assert gated_noise_floor_maxsim(eye, w, opposite) == 0.0  # clipped below at 0
    assert gated_noise_floor_maxsim(q, w[:3], q) == 0.0  # weight / token count mismatch


def test_three_stage_search_with_weights_ranks_like_brute_force_gated_scorer() -> None:
    rng = np.random.default_rng(4)
    index = ThreeStageMultiVectorIndex()
    docs = {f"doc-{i}": _unit(rng, int(rng.integers(4, 30))) for i in range(60)}
    for uid, vecs in docs.items():
        index.add(uid, record_from_unit_vectors(vecs))
    q = docs["doc-17"][:6] + 0.05 * rng.standard_normal((6, 64)).astype(np.float32)
    q = l2_normalize_rows(q)
    w = rng.uniform(0.2, 1.5, 6).astype(np.float32)
    hits = index.search(q, top_k=10, shortlist_k=60, rerank_k=60, query_weights=w)
    brute = sorted(
        (
            (
                uid,
                gated_noise_floor_maxsim(q, w, record_from_unit_vectors(v).dequantized_centroids()),
            )
            for uid, v in docs.items()
        ),
        key=lambda t: (-t[1], t[0]),
    )[:10]
    assert [h[0] for h in hits] == [b[0] for b in brute]
    assert hits[0][0] == "doc-17"
    np.testing.assert_allclose([h[1] for h in hits], [b[1] for b in brute], rtol=1e-5)


@pytest.mark.parametrize("seed", range(5))
def test_length_sorted_batches_partition_and_budgets(seed: int) -> None:
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, 3000, 200).tolist()
    lengths[7] = 50_000  # longer than the token budget alone: must still get its own batch
    batches = _length_sorted_batches(lengths, max_batch_size=8, max_batch_tokens=16384)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(lengths)))
    assert [lengths[i] for i in flat] == sorted(lengths)
    for b in batches:
        assert 1 <= len(b) <= 8
        assert len(b) == 1 or len(b) * max(lengths[i] for i in b) <= 16384
    assert [7] in batches


def test_length_sorted_batches_empty() -> None:
    assert _length_sorted_batches([], max_batch_size=8, max_batch_tokens=100) == []


@pytest.mark.parametrize(
    ("peak_vram_mib", "max_batch_tokens", "expected"),
    [
        (-100, 16384, 1),
        (0, 16384, 1),
        (OMNIEVIE_BASE_VRAM_MIB - 1, 16384, 1),
        (OMNIEVIE_BASE_VRAM_MIB, 16384, 1),
        (12288, 16384, 3200),
        (16384, 16384, 8320),
        (22835, 16384, 16383),
        (22836, 16384, 16384),
        (24576, 16384, 16384),
        (24576, 4096, 4096),
        (24576, 0, 1),
    ],
)
def test_image_batch_token_budget_derives_from_vram_budget(
    peak_vram_mib: int, max_batch_tokens: int, expected: int
) -> None:
    assert image_batch_token_budget(peak_vram_mib, max_batch_tokens=max_batch_tokens) == expected


def test_image_batch_token_budget_is_monotone_in_vram_budget() -> None:
    budgets = [
        image_batch_token_budget(vram, max_batch_tokens=16384) for vram in range(8192, 26625, 512)
    ]
    assert budgets == sorted(budgets)
    assert budgets[0] == 1
    assert budgets[-1] == 16384
    assert OMNIEVIE_VISUAL_MIB_PER_TOKEN > 0.0


@pytest.mark.parametrize(
    ("peak_vram_mib", "size", "expected"),
    [
        # Default 12 GiB budget: small photos keep bs=8, all 7 bakeoff page sizes run bs=1.
        (12288, (500, 375), 8),
        (12288, (500, 333), 8),
        (12288, (256, 64), 8),
        (12288, (640, 480), 8),
        (12288, (1386, 1969), 1),
        (12288, (1386, 1970), 1),
        (12288, (1387, 1970), 1),
        (12288, (1653, 2339), 1),
        (12288, (1654, 2339), 1),
        (12288, (2339, 1654), 1),
        (12288, (1700, 2200), 1),
        (12288, (4000, 6000), 1),
        # 16 GiB coexistence budget (8,320 visual tokens): bs=2..3 on pages, bs=8 on photos.
        (16384, (500, 375), 8),
        (16384, (1387, 1970), 3),
        (16384, (1700, 2200), 2),
        (16384, (1654, 2339), 2),
        (16384, (2339, 1654), 2),
        (16384, (4000, 6000), 2),
        # Large VRAM budget hits the max_batch_tokens=16384 ceiling.
        (24576, (1387, 1970), 6),
        (24576, (1700, 2200), 4),
        (24576, (4000, 6000), 4),
        # Tight/zero/negative VRAM budgets floor safely at bs=1.
        (9728, (500, 375), 1),
        (0, (1700, 2200), 1),
        (-512, (1700, 2200), 1),
        # Non-32-aligned small image stays at bs=8 under default budget.
        (12288, (33, 33), 8),
    ],
)
def test_image_batch_limit_respects_vram_and_token_budget(
    peak_vram_mib: int, size: tuple[int, int], expected: int
) -> None:
    backend = OmniEVIE4BBackend(
        max_batch_size=8,
        max_batch_tokens=16384,
        max_image_tokens=4096,
        peak_vram_mib=peak_vram_mib,
    )
    assert backend._image_batch_limit(*size) == expected


def test_default_constructor_pins_page_limit_to_12gib_budget() -> None:
    """Default OmniEVIE4BBackend() enforces bs=1 on pages and bs=8 on small photos."""
    backend = OmniEVIE4BBackend()
    assert backend.peak_vram_mib == 12288
    assert backend._image_batch_limit(1700, 2200) == 1
    assert backend._image_batch_limit(1654, 2339) == 1
    assert backend._image_batch_limit(1387, 1970) == 1
    assert backend._image_batch_limit(500, 375) == 8


def test_image_batch_limit_respects_lower_max_batch_tokens_and_clamps_inputs() -> None:
    # Explicit lower max_batch_tokens still caps even when peak_vram_mib is generous.
    capped = OmniEVIE4BBackend(
        max_batch_size=8, max_batch_tokens=4096, max_image_tokens=4096, peak_vram_mib=32768
    )
    assert capped._image_batch_limit(1700, 2200) == 1
    assert capped._image_batch_limit(500, 375) == 8

    # Smaller max_image_tokens (e.g. 1024) scales the page batch limit up inside 12 GiB.
    cap_1024 = OmniEVIE4BBackend(
        max_batch_size=8, max_batch_tokens=16384, max_image_tokens=1024, peak_vram_mib=12288
    )
    assert cap_1024._image_batch_limit(1700, 2200) == 3

    # Non-positive peak_vram_mib and max_image_tokens clamp safely without disabling budgeting.
    clamped = OmniEVIE4BBackend(
        max_batch_size=8, max_batch_tokens=16384, max_image_tokens=0, peak_vram_mib=-100
    )
    assert clamped.peak_vram_mib == 0
    assert clamped._image_batch_limit(1700, 2200) == 1


class _FakeArray:
    """Minimal torch-like NumPy wrapper so CPU tests need neither torch nor omnievie."""

    def __init__(self, data: np.ndarray) -> None:
        self._arr = np.asarray(data)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    def bool(self) -> _FakeArray:
        return _FakeArray(self._arr.astype(bool))

    def contiguous(self) -> _FakeArray:
        return _FakeArray(np.ascontiguousarray(self._arr))

    def tolist(self) -> Any:
        return self._arr.tolist()

    def numpy(self) -> np.ndarray:
        return self._arr

    def __getitem__(self, item: Any) -> _FakeArray:
        if isinstance(item, _FakeArray):
            item = item._arr
        return _FakeArray(self._arr[item])

    def __eq__(self, other: object) -> _FakeArray:  # type: ignore[override]
        val = other._arr if isinstance(other, _FakeArray) else other
        return _FakeArray(self._arr == val)


def test_image_token_batches_enforces_vram_page_limit_and_preserves_order() -> None:
    """Verify actual batch splitting on mixed-size pages + photos without loading CUDA/torch."""
    image_token_id = 99

    def run_with_vram(peak_vram_mib: int) -> tuple[list[tuple[tuple[int, int], int]], list[float]]:
        recorded_batches: list[tuple[tuple[int, int], int]] = []

        class _FakeProcessor:
            def __init__(self) -> None:
                self.image_token_id = image_token_id

            def document_images(self, images: list[Image.Image]) -> dict[str, Any]:
                sizes = {im.size for im in images}
                assert len(sizes) == 1, f"mixed sizes in one forward batch: {sizes}"
                recorded_batches.append((images[0].size, len(images)))
                # Use a small synthetic grid (4x4 -> 4 visual tokens) while preserving im.size.
                n = len(images)
                ids = np.full((n, 6), image_token_id, dtype=np.int64)
                ids[:, 0] = 1
                ids[:, -1] = 2
                mask = np.ones((n, 6), dtype=np.int64)
                grid = np.tile(np.array([[1, 4, 4]], dtype=np.int64), (n, 1))
                # Encode each image's red channel so we can verify original-order scattering.
                tags = np.array([int(np.asarray(im)[0, 0, 0]) for im in images], dtype=np.float32)
                return {
                    "input_ids": _FakeArray(ids),
                    "attention_mask": _FakeArray(mask),
                    "image_grid_thw": _FakeArray(grid),
                    "_tags": tags,
                }

        class _FakeModel:
            def __init__(self) -> None:
                self.processor = _FakeProcessor()

            def _run(self, enc: dict[str, Any]) -> _FakeArray:
                tags: np.ndarray = enc["_tags"]
                out = np.zeros((len(tags), 6, 4), dtype=np.float32)
                out[:, :, 0] = tags[:, None]
                return _FakeArray(out)

        backend = OmniEVIE4BBackend(
            max_batch_size=8,
            max_batch_tokens=16384,
            max_image_tokens=4096,
            peak_vram_mib=peak_vram_mib,
            allow_gpu=False,
        )
        backend._model = _FakeModel()
        backend._device_loaded = "gpu"

        # Interleave 9 small photos (500x375) with mixed document pages.
        specs: list[tuple[int, int, int]] = [
            (1700, 2200, 10),
            (500, 375, 20),
            (1654, 2339, 30),
            (1387, 1970, 40),
            (1700, 2200, 50),
            (1387, 1970, 60),
            (1654, 2339, 70),
            (1387, 1970, 80),
            (1387, 1970, 90),
            *[(500, 375, 100 + i) for i in range(8)],
        ]
        imgs = [Image.new("RGB", (w, h), color=(tag, 0, 0)) for w, h, tag in specs]
        out = backend._image_token_batches(imgs, device="gpu")
        recovered_tags = [float(tok.numpy()[0, 0]) for tok, _ in out]
        assert recovered_tags == [float(tag) for _, _, tag in specs]
        return recorded_batches, recovered_tags

    batches_12g, _ = run_with_vram(12288)
    page_batches_12g = [n for sz, n in batches_12g if sz != (500, 375)]
    photo_batches_12g = [n for sz, n in batches_12g if sz == (500, 375)]
    assert page_batches_12g == [1] * 8  # every document page runs bs=1 at 12 GiB
    assert photo_batches_12g == [8, 1]  # 9 photos batch as 8 + 1

    batches_16g, _ = run_with_vram(16384)
    by_size_16g: dict[tuple[int, int], list[int]] = {}
    for sz, n in batches_16g:
        by_size_16g.setdefault(sz, []).append(n)
    assert by_size_16g[(500, 375)] == [8, 1]
    assert by_size_16g[(1700, 2200)] == [2]
    assert by_size_16g[(1654, 2339)] == [2]
    assert by_size_16g[(1387, 1970)] == [3, 1]


def test_text_token_vectors_not_throttled_by_tight_peak_vram_mib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text batching stays governed by max_batch_tokens=16384 even when peak_vram_mib is tight."""
    import sys

    monkeypatch.setitem(
        sys.modules,
        "omnievie",
        SimpleNamespace(prompts=SimpleNamespace(AUG_TOKEN=" <aug>", AUG_COUNT=1)),
    )
    seen_batch_sizes: list[int] = []

    class _FakeTokenizer:
        padding_side = "left"

        def __call__(self, texts: list[str]) -> dict[str, list[list[int]]]:
            # Each text has 1,000 tokens -> 8 texts = 8,000 tokens (< 16,384, > 3,200).
            return {"input_ids": [[1] * 1000 for _ in texts]}

    class _FakeInnerProcessor:
        def __call__(self, *, text: list[str], padding: str, return_tensors: str) -> dict[str, Any]:
            _ = padding, return_tensors
            seen_batch_sizes.append(len(text))
            n = len(text)
            return {"attention_mask": _FakeArray(np.ones((n, 4), dtype=np.int64))}

    class _FakeModel:
        def __init__(self) -> None:
            self.processor = SimpleNamespace(
                tokenizer=_FakeTokenizer(), processor=_FakeInnerProcessor()
            )

        def _run(self, enc: dict[str, Any]) -> _FakeArray:
            n = enc["attention_mask"].shape[0]
            return _FakeArray(np.ones((n, 4, 8), dtype=np.float32))

    backend = OmniEVIE4BBackend(
        max_batch_size=8, max_batch_tokens=16384, peak_vram_mib=0, allow_gpu=False
    )
    backend._model = _FakeModel()
    backend._device_loaded = "gpu"

    vecs = backend.text_token_vectors([f"doc {i}" for i in range(8)], device="gpu")
    assert len(vecs) == 8
    assert seen_batch_sizes == [8]


@pytest.fixture
def omnievie_runtime_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("media_index.omnievie_backend.runtime_unavailable_reason", lambda: None)


@pytest.mark.usefixtures("omnievie_runtime_ok")
def test_create_backend_serves_omnievie_model_id_without_loading_it() -> None:
    import sys

    from media_index.backend import create_backend

    loaded_before = "omnievie" in sys.modules
    backend = create_backend(
        "transformers", model_id="tencent/OmniEVIE-4B", peak_vram_mib=14336, batch_size=4
    )

    assert isinstance(backend, OmniEVIE4BBackend)
    assert backend.model_id == "tencent/OmniEVIE-4B"
    assert backend.peak_vram_mib == 14336
    assert backend._max_batch_size == 4
    assert backend.layout_space_id() == "tencent/OmniEVIE-4B:multi_vector_int8:omnievie-v2-d64:mean"
    assert not backend.supports_cpu
    assert not backend.gpu_resident
    assert ("omnievie" in sys.modules) == loaded_before


@pytest.mark.usefixtures("omnievie_runtime_ok")
def test_create_backend_omnievie_defaults() -> None:
    from media_index.backend import OMNIEVIE_MODEL_ID, create_backend
    from media_index.omnievie_backend import DEFAULT_OMNIEVIE_MODEL_ID

    backend = create_backend("transformers", model_id="tencent/OmniEVIE-4B")

    assert OMNIEVIE_MODEL_ID == DEFAULT_OMNIEVIE_MODEL_ID
    assert isinstance(backend, OmniEVIE4BBackend)
    assert backend.peak_vram_mib == 12288
    assert backend._max_batch_size == 8


@pytest.mark.usefixtures("omnievie_runtime_ok")
def test_create_backend_refuses_omnievie_without_gpu() -> None:
    from media_index.backend import create_backend

    with pytest.raises(ValueError, match="only on CUDA"):
        create_backend("transformers", model_id="tencent/OmniEVIE-4B", allow_gpu=False)


def test_create_backend_refuses_omnievie_when_runtime_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from media_index.backend import create_backend

    monkeypatch.setattr(
        "media_index.omnievie_backend.runtime_unavailable_reason", lambda: "no omnievie here"
    )
    with pytest.raises(RuntimeError, match="cannot run here: no omnievie here"):
        create_backend("transformers", model_id="tencent/OmniEVIE-4B")


@pytest.mark.parametrize("module", ["omnievie", "flash_attn"])
def test_runtime_unavailable_reason_names_an_unimportable_module(
    monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    import sys

    from media_index.omnievie_backend import runtime_unavailable_reason

    for name in ("omnievie", "flash_attn"):
        monkeypatch.setitem(sys.modules, name, None if name == module else SimpleNamespace())
    reason = runtime_unavailable_reason()
    assert reason is not None and f"cannot import {module}" in reason


def test_gpu_only_backend_never_picks_the_cpu_for_audio_enrichment() -> None:
    from media_index.qwen3_omni import _select_embed_device

    class Probe:
        def driver_vram_free_bytes(self) -> int:
            return 0  # far below the backend's budget

    backend = OmniEVIE4BBackend()
    backend.__class__ = type(
        "_CudaOmniEVIE", (OmniEVIE4BBackend,), {"supports_gpu": property(lambda self: True)}
    )
    assert _select_embed_device(backend, "auto", Probe()) == "gpu"
    with pytest.raises(RuntimeError, match="only on the GPU"):
        _select_embed_device(backend, "cpu", Probe())
    backend.__class__ = OmniEVIE4BBackend  # CUDA gone: no device would work
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        _select_embed_device(backend, "auto", Probe())


@pytest.mark.usefixtures("omnievie_runtime_ok")
def test_omnievie_local_files_only_loads_from_the_cache_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import sys

    from media_index.backend import create_backend

    calls: list[tuple[str, str, bool]] = []

    def hf_hub_download(repo_id: str, filename: str, *, local_files_only: bool = False) -> str:
        calls.append((repo_id, filename, local_files_only))
        return str(tmp_path / filename)

    # The project venv lacks huggingface_hub; the omnievie extra brings it.
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=hf_hub_download)
    )
    offline = create_backend("transformers", model_id="tencent/OmniEVIE-4B", local_files_only=True)
    assert isinstance(offline, OmniEVIE4BBackend)
    assert offline._checkpoint_source() == str(tmp_path)
    assert calls == [("tencent/OmniEVIE-4B", "config.json", True)]
    assert offline.model_id == "tencent/OmniEVIE-4B"  # the space keeps the Hub ID
    online = create_backend("transformers", model_id="tencent/OmniEVIE-4B")
    assert isinstance(online, OmniEVIE4BBackend)
    assert online._checkpoint_source() == "tencent/OmniEVIE-4B"
    assert len(calls) == 1


def test_cli_exits_cleanly_when_omnievie_cannot_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    from media_index import cli

    monkeypatch.setattr(
        "media_index.omnievie_backend.runtime_unavailable_reason", lambda: "no CUDA"
    )
    code = cli.main(
        [
            "--db",
            str(tmp_path / "i.db"),
            "index",
            str(tmp_path),
            "--model",
            "tencent/OmniEVIE-4B",
            "--asr",
            "none",
        ]
    )
    assert code == 2
    assert "cannot run here: no CUDA" in capsys.readouterr().err
