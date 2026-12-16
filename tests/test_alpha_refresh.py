"""Tests for targeted one-time refresh of transparent images indexed before compositing (#24)."""

from __future__ import annotations

import io
import os
import sqlite3
import struct
import warnings
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from PIL import Image

from media_index import indexer as indexer_module
from media_index import transformers_backend
from media_index.backend import StubImageBackend
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.multivector import MultiVectorRecord, record_from_unit_vectors
from media_index.protocol import DeviceUsed, PoolMode
from media_index.store import MediaIndexStore, UnitRecord
from media_index.transformers_backend import (
    NEUTRAL_FILL,
    WHITE_FILL,
    composite_to_rgb,
    has_visible_transparency,
)


class SingleVectorPixelBackend(StubImageBackend):
    """Pure single-vector stub whose vectors depend on decoded pixels."""

    def __init__(self, *, model_id: str = "pixel-single-v1") -> None:
        super().__init__(dim=32, model_id=model_id)
        self.encoded: list[str] = []
        self.fail_names: set[str] = set()

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        self.encoded.extend(key for key, _ in items)
        return super().encode_image_bytes(items, pool=pool, device=device)

    def _embed_single_bytes(self, raw_bytes: bytes, pool: PoolMode) -> np.ndarray:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = transformers_backend.composite_to_rgb(img)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return super()._embed_single_bytes(buf.getvalue(), pool)


class FailingSingleVectorPixelBackend(SingleVectorPixelBackend):
    """Single-vector backend that records per-item failures for named files."""

    def encode_image_bytes(
        self,
        items: Sequence[tuple[str, bytes]],
        *,
        pool: PoolMode = "mean",
        device: DeviceUsed = "cpu",
    ) -> tuple[dict[str, np.ndarray], dict[str, str]]:
        self.encoded.extend(key for key, _ in items)
        vectors: dict[str, np.ndarray] = {}
        errors: dict[str, str] = {}
        for key, raw_bytes in items:
            if Path(key).name in self.fail_names:
                errors[key] = "synthetic encode failure"
                continue
            try:
                vectors[key] = self._embed_single_bytes(raw_bytes, pool)
            except Exception as exc:
                errors[key] = f"{type(exc).__name__}: {exc}"
        return vectors, errors


class MultiVectorPixelBackend(SingleVectorPixelBackend):
    """Multi-vector stub whose file and unit multi-vectors depend on composited pixels."""

    def __init__(self, *, model_id: str = "pixel-mv-v1") -> None:
        super().__init__(model_id=model_id)
        self.mv_image_count = 0

    def encode_images_multi_vector(
        self, images: Sequence[Any], *, device: DeviceUsed = "cpu"
    ) -> list[MultiVectorRecord | None]:
        _ = device
        self.mv_image_count += len(images)
        records: list[MultiVectorRecord | None] = []
        for img in images:
            px = np.asarray(img.resize((4, 4)), dtype=np.float32).reshape(16, 3) / 255.0
            records.append(record_from_unit_vectors(np.concatenate([px, 1.0 - px], axis=1)))
        return records


def _legacy_convert(image: Image.Image, *args: Any, **kwargs: Any) -> Image.Image:
    _ = args, kwargs
    return image.convert("RGB")


def _make_indexer(db: Path, backend: StubImageBackend) -> tuple[MediaIndexStore, MediaIndexer]:
    store = MediaIndexStore(db)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: False,
        supports_gpu=False,
    )
    return store, MediaIndexer(store=store, backend=backend, gpu=gpu)


def _strip_alpha_column(db: Path) -> None:
    """Simulate a pre-upgrade SQLite database with no ``alpha_unchecked`` column."""
    conn = sqlite3.connect(db)
    try:
        conn.execute("DROP INDEX IF EXISTS idx_vectors_alpha_unchecked")
        cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(file_vectors)")}
        if "alpha_unchecked" in cols:
            conn.execute("ALTER TABLE file_vectors DROP COLUMN alpha_unchecked")
        conn.commit()
    finally:
        conn.close()


def _snapshot_rows(
    db: Path, layout_space_id: str
) -> dict[str, tuple[bytes, float, int, bytes | None, bytes | None, float | None]]:
    """Return per-filename snapshots of file and unit vector columns for ``layout_space_id``."""
    conn = sqlite3.connect(db)
    try:
        cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(file_vectors)")}
        has_flag = "alpha_unchecked" in cols
        flag_expr = "alpha_unchecked" if has_flag else "0"
        out: dict[str, tuple[bytes, float, int, bytes | None, bytes | None, float | None]] = {}
        for path, blob, updated, flag in conn.execute(
            f"SELECT path, vector_blob, updated_at, {flag_expr} "
            "FROM file_vectors WHERE layout_space_id = ?",
            (layout_space_id,),
        ):
            uv = conn.execute(
                "SELECT vector_blob, multi_vector_blob, updated_at "
                "FROM unit_vectors WHERE path = ? AND layout_space_id = ?",
                (path, layout_space_id),
            ).fetchone()
            out[Path(path).name] = (
                bytes(blob),
                float(updated),
                int(flag),
                None if uv is None or uv[0] is None else bytes(uv[0]),
                None if uv is None or uv[1] is None else bytes(uv[1]),
                None if uv is None else float(uv[2]),
            )
        return out
    finally:
        conn.close()


def _roundtrip(img: Image.Image, fmt: str, **kwargs: Any) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return Image.open(io.BytesIO(buf.getvalue()))


def test_has_visible_transparency_matches_composite_to_rgb() -> None:
    """Probe matches when compositing blends pixels across Pillow image modes and formats."""
    palette_used = Image.new("P", (8, 8), 1)
    palette_used.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    palette_bytes = Image.new("P", (8, 8), 0)
    palette_bytes.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
    rgb = Image.new("RGB", (8, 8), (255, 0, 0))
    gray = Image.new("L", (8, 8), 7)
    rgba_clear = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    rgba_opaque = Image.new("RGBA", (8, 8), (10, 200, 30, 255))

    apng_buf = io.BytesIO()
    rgba_opaque.save(apng_buf, format="PNG", save_all=True, append_images=[rgba_clear])

    cases: list[tuple[str, Image.Image, bool, tuple[int, int, int]]] = [
        ("rgba_clear_hidden_red", _roundtrip(rgba_clear, "PNG"), True, NEUTRAL_FILL),
        (
            "rgba_half",
            _roundtrip(Image.new("RGBA", (8, 8), (255, 0, 0, 128)), "PNG"),
            True,
            NEUTRAL_FILL,
        ),
        (
            "rgba_clear_neutral_fill",
            _roundtrip(Image.new("RGBA", (8, 8), (*NEUTRAL_FILL, 0)), "PNG"),
            True,
            WHITE_FILL,
        ),
        ("rgba_opaque", _roundtrip(rgba_opaque, "PNG"), False, NEUTRAL_FILL),
        ("la_clear", _roundtrip(Image.new("LA", (8, 8), (90, 0)), "PNG"), True, NEUTRAL_FILL),
        ("la_opaque", _roundtrip(Image.new("LA", (8, 8), (90, 255)), "PNG"), False, NEUTRAL_FILL),
        ("p_trns_used", _roundtrip(palette_used, "PNG", transparency=1), True, NEUTRAL_FILL),
        ("p_trns_unused", _roundtrip(palette_used, "PNG", transparency=0), False, NEUTRAL_FILL),
        (
            "p_trns_bytes_partial",
            _roundtrip(palette_bytes, "PNG", transparency=bytes([128, 255])),
            True,
            NEUTRAL_FILL,
        ),
        (
            "p_trns_bytes_all_255",
            _roundtrip(palette_bytes, "PNG", transparency=bytes([255, 255])),
            False,
            NEUTRAL_FILL,
        ),
        ("rgb_trns_present", _roundtrip(rgb, "PNG", transparency=(255, 0, 0)), True, NEUTRAL_FILL),
        ("rgb_trns_absent", _roundtrip(rgb, "PNG", transparency=(0, 0, 255)), False, NEUTRAL_FILL),
        ("l_trns_present", _roundtrip(gray, "PNG", transparency=7), True, NEUTRAL_FILL),
        ("l_trns_absent", _roundtrip(gray, "PNG", transparency=9), False, NEUTRAL_FILL),
        ("rgb_png", _roundtrip(rgb, "PNG"), False, NEUTRAL_FILL),
        ("jpeg", _roundtrip(rgb, "JPEG"), False, NEUTRAL_FILL),
        ("gif_trns", _roundtrip(palette_used, "GIF", transparency=1), True, NEUTRAL_FILL),
        ("gif_opaque", _roundtrip(palette_used, "GIF"), False, NEUTRAL_FILL),
        ("webp_clear", _roundtrip(rgba_clear, "WEBP", lossless=True), True, NEUTRAL_FILL),
        ("webp_opaque", _roundtrip(rgba_opaque, "WEBP", lossless=True), False, NEUTRAL_FILL),
        ("tiff_rgba", _roundtrip(rgba_clear, "TIFF"), True, NEUTRAL_FILL),
        ("apng_f0_opaque", Image.open(io.BytesIO(apng_buf.getvalue())), False, NEUTRAL_FILL),
    ]

    for name, img, expected, bg in cases:
        with img:
            assert has_visible_transparency(img) is expected, name
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                differs = composite_to_rgb(img, bg).tobytes() != img.convert("RGB").tobytes()
            assert differs is expected, name


async def test_refresh_matches_fresh_index_and_skips_opaque(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance: legacy transparent images match fresh index; opaque rows are untouched."""
    root = tmp_path / "lib"
    root.mkdir()
    Image.new("RGBA", (24, 24), (255, 0, 0, 0)).save(root / "clear.png")
    # Transparent PNG stored under a .jpg name must still be caught (no suffix shortcut).
    Image.new("RGBA", (24, 24), (0, 255, 0, 64)).save(root / "mislabeled.jpg", format="PNG")
    Image.new("RGB", (24, 24), (20, 160, 40)).save(root / "opaque.png")
    Image.new("RGBA", (24, 24), (40, 40, 200, 255)).save(root / "opaque_alpha.png")
    Image.new("RGB", (24, 24), (200, 200, 30)).save(root / "photo.jpg")

    legacy_db = tmp_path / "legacy.db"
    with monkeypatch.context() as old:
        old.setattr(transformers_backend, "composite_to_rgb", _legacy_convert)
        old.setattr(indexer_module, "composite_to_rgb", _legacy_convert)
        legacy_backend = MultiVectorPixelBackend()
        layout_id = legacy_backend.layout_space_id("mean")
        store, idx = _make_indexer(legacy_db, legacy_backend)
        await idx.index_folders([str(root)])
        store.close()
    _strip_alpha_column(legacy_db)
    legacy = _snapshot_rows(legacy_db, layout_id)

    fresh_db = tmp_path / "fresh.db"
    store, idx = _make_indexer(fresh_db, MultiVectorPixelBackend())
    await idx.index_folders([str(root)])
    store.close()
    fresh = _snapshot_rows(fresh_db, layout_id)
    assert legacy["clear.png"][0] != fresh["clear.png"][0]
    assert legacy["mislabeled.jpg"][0] != fresh["mislabeled.jpg"][0]

    backend = MultiVectorPixelBackend()
    store, idx = _make_indexer(legacy_db, backend)
    gen_before = store.vector_generation()
    res = await idx.index_folders([str(root)])
    assert res["state"] == "idle"
    assert res["indexed"] == 2
    assert res["skipped"] == 3
    assert store.vector_generation() == gen_before
    assert set(backend.encoded) == {str(root / "clear.png"), str(root / "mislabeled.jpg")}
    assert backend.mv_image_count == 2

    refreshed = _snapshot_rows(legacy_db, layout_id)
    for name in ("clear.png", "mislabeled.jpg"):
        assert refreshed[name][0] == fresh[name][0]
        assert refreshed[name][2] == 0
        assert refreshed[name][3] == fresh[name][3]
        assert refreshed[name][4] == fresh[name][4]
        assert refreshed[name][4] != legacy[name][4]
    for name in ("opaque.png", "opaque_alpha.png", "photo.jpg"):
        assert refreshed[name] == legacy[name]
    assert store.get_alpha_unchecked_paths(layout_id) == set()

    # Idempotent: a subsequent run probes and encodes nothing.
    backend.encoded.clear()
    backend.mv_image_count = 0
    probed: list[str] = []
    orig_probe = indexer_module._probe_image_transparency

    def _spy_probe(*args: Any, **kwargs: Any) -> Literal["opaque", "refresh", "skip"]:
        probed.append(str(args[0]))
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(indexer_module, "_probe_image_transparency", _spy_probe)
    res2 = await idx.index_folders([str(root)])
    assert res2["indexed"] == 0
    assert res2["skipped"] == 5
    assert backend.encoded == []
    assert backend.mv_image_count == 0
    assert probed == []
    assert _snapshot_rows(legacy_db, layout_id) == refreshed
    store.close()


async def test_migration_marks_images_evicts_image_caches_and_runs_once(tmp_path: Path) -> None:
    """Legacy open marks only images, evicts only image caches, and second open is a no-op."""
    root = tmp_path / "lib"
    root.mkdir()
    Image.new("RGBA", (16, 16), (255, 0, 0, 0)).save(root / "a.png")
    (root / "note.txt").write_text("hello world\n", encoding="utf-8")

    db = tmp_path / "index.db"
    backend = SingleVectorPixelBackend()
    layout_id = backend.layout_space_id("mean")
    store, idx = _make_indexer(db, backend)
    await idx.index_folders([str(root)])

    vec = np.ones(32, dtype=np.float32)
    store.put_ephemeral_vector(digest="sha-plain-img", layout_space_id=layout_id, vector=vec)
    store.put_ephemeral_vector(
        digest="sha-v2-img",
        layout_space_id=f"{layout_id}|pool=mean|mod=image|ext=image:v1",
        vector=vec,
    )
    store.put_ephemeral_vector(
        digest="sha-v2-vid",
        layout_space_id=f"{layout_id}|pool=mean|mod=video|ext=video:v1",
        vector=vec,
    )
    img_unit = UnitRecord(
        unit_id="u#image=0",
        kind="image",
        unit_index=0,
        vector=vec,
    )
    vid_unit = UnitRecord(
        unit_id="u#vseg=0",
        kind="video",
        unit_index=0,
        vector=vec,
    )
    store.upsert_v2_variant(
        sha256="sha-var-img",
        layout_space_id=layout_id,
        extraction_key="image:v1",
        vector=vec,
        units=[img_unit],
    )
    store.upsert_v2_variant(
        sha256="sha-var-vid",
        layout_space_id=layout_id,
        extraction_key="video:v1",
        vector=vec,
        units=[vid_unit],
    )
    gen_before = store.vector_generation()
    before_rows = _snapshot_rows(db, layout_id)
    store.close()

    _strip_alpha_column(db)

    migrated = MediaIndexStore(db)
    assert migrated.vector_generation() == gen_before
    assert migrated.get_alpha_unchecked_paths(layout_id) == {str(root / "a.png")}
    after_rows = _snapshot_rows(db, layout_id)
    assert after_rows["a.png"][1] == before_rows["a.png"][1]
    assert after_rows["note.txt"][2] == 0

    assert migrated.get_ephemeral_vectors(["sha-plain-img"], layout_id) == {}
    assert (
        migrated.get_ephemeral_vectors(
            ["sha-v2-img"], f"{layout_id}|pool=mean|mod=image|ext=image:v1"
        )
        == {}
    )
    assert "sha-v2-vid" in migrated.get_ephemeral_vectors(
        ["sha-v2-vid"], f"{layout_id}|pool=mean|mod=video|ext=video:v1"
    )
    assert (
        migrated.get_v2_variant_vector(
            sha256="sha-var-img", layout_space_id=layout_id, extraction_key="image:v1"
        )
        is None
    )
    assert (
        migrated.get_v2_variant_vector(
            sha256="sha-var-vid", layout_space_id=layout_id, extraction_key="video:v1"
        )
        is not None
    )
    assert (
        migrated._conn.execute(
            "SELECT COUNT(*) FROM v2_variant_units WHERE extraction_key LIKE 'image:%'"
        ).fetchone()[0]
        == 0
    )

    # Clear mark and refill image caches; reopening must not re-run migration.
    st = (root / "a.png").stat()
    assert (
        migrated.clear_alpha_unchecked(
            layout_id, [(str(root / "a.png"), st.st_size, st.st_mtime_ns)]
        )
        == 1
    )
    migrated.put_ephemeral_vector(digest="sha-fresh-img", layout_space_id=layout_id, vector=vec)
    migrated.upsert_v2_variant(
        sha256="sha-fresh-var",
        layout_space_id=layout_id,
        extraction_key="image:v1",
        vector=vec,
        units=[img_unit],
    )
    migrated.close()

    reopened = MediaIndexStore(db)
    assert reopened.get_alpha_unchecked_paths(layout_id) == set()
    assert "sha-fresh-img" in reopened.get_ephemeral_vectors(["sha-fresh-img"], layout_id)
    assert (
        reopened.get_v2_variant_vector(
            sha256="sha-fresh-var", layout_space_id=layout_id, extraction_key="image:v1"
        )
        is not None
    )
    reopened.close()


async def test_multi_layout_and_pure_single_vector_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refreshing one layout (pure single-vector) leaves another layout (multi-vector) marked."""
    root = tmp_path / "lib"
    root.mkdir()
    Image.new("RGBA", (24, 24), (255, 0, 0, 0)).save(root / "clear.png")
    Image.new("RGB", (24, 24), (10, 120, 200)).save(root / "opaque.png")

    db = tmp_path / "multi.db"
    single_id = SingleVectorPixelBackend().layout_space_id("mean")
    mv_id = MultiVectorPixelBackend().layout_space_id("mean")

    with monkeypatch.context() as old:
        old.setattr(transformers_backend, "composite_to_rgb", _legacy_convert)
        old.setattr(indexer_module, "composite_to_rgb", _legacy_convert)
        store, idx_a = _make_indexer(db, SingleVectorPixelBackend())
        await idx_a.index_folders([str(root)])
        store.close()
        store, idx_b = _make_indexer(db, MultiVectorPixelBackend())
        await idx_b.index_folders([str(root)])
        store.close()
    _strip_alpha_column(db)
    legacy_a = _snapshot_rows(db, single_id)
    legacy_b = _snapshot_rows(db, mv_id)

    fresh_a_db = tmp_path / "fresh_a.db"
    store, idx = _make_indexer(fresh_a_db, SingleVectorPixelBackend())
    await idx.index_folders([str(root)])
    store.close()
    fresh_a = _snapshot_rows(fresh_a_db, single_id)

    fresh_b_db = tmp_path / "fresh_b.db"
    store, idx = _make_indexer(fresh_b_db, MultiVectorPixelBackend())
    await idx.index_folders([str(root)])
    store.close()
    fresh_b = _snapshot_rows(fresh_b_db, mv_id)

    # Refresh layout A (pure single-vector) first.
    backend_a = SingleVectorPixelBackend()
    store, idx_a = _make_indexer(db, backend_a)
    await idx_a.index_folders([str(root)])
    assert backend_a.encoded == [str(root / "clear.png")]
    after_a_layout_a = _snapshot_rows(db, single_id)
    after_a_layout_b = _snapshot_rows(db, mv_id)
    assert after_a_layout_a["clear.png"][0] == fresh_a["clear.png"][0]
    assert after_a_layout_a["clear.png"][3] == fresh_a["clear.png"][3]
    assert after_a_layout_a["clear.png"][4] is None
    assert after_a_layout_a["opaque.png"] == legacy_a["opaque.png"]
    assert store.get_alpha_unchecked_paths(single_id) == set()
    # Layout B must remain untouched and still marked for refresh.
    assert store.get_alpha_unchecked_paths(mv_id) == {
        str(root / "clear.png"),
        str(root / "opaque.png"),
    }
    assert after_a_layout_b["clear.png"][0] == legacy_b["clear.png"][0]
    assert after_a_layout_b["clear.png"][4] == legacy_b["clear.png"][4]
    store.close()

    # Now refresh layout B (multi-vector).
    backend_b = MultiVectorPixelBackend()
    store, idx_b = _make_indexer(db, backend_b)
    await idx_b.index_folders([str(root)])
    assert backend_b.encoded == [str(root / "clear.png")]
    assert backend_b.mv_image_count == 1
    after_b_layout_b = _snapshot_rows(db, mv_id)
    assert after_b_layout_b["clear.png"][0] == fresh_b["clear.png"][0]
    assert after_b_layout_b["clear.png"][3] == fresh_b["clear.png"][3]
    assert after_b_layout_b["clear.png"][4] == fresh_b["clear.png"][4]
    assert after_b_layout_b["opaque.png"] == legacy_b["opaque.png"]
    assert store.get_alpha_unchecked_paths(mv_id) == set()
    store.close()


async def test_embed_images_persist_does_not_strand_stale_unit_vectors_and_v2_skips_unchecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``embed_images(persist=True)`` keeps ``alpha_unchecked`` while unit rows remain stale."""
    root = tmp_path / "lib"
    root.mkdir()
    clear = root / "clear.png"
    Image.new("RGBA", (24, 24), (255, 0, 0, 0)).save(clear)

    db = tmp_path / "legacy.db"
    with monkeypatch.context() as old:
        old.setattr(transformers_backend, "composite_to_rgb", _legacy_convert)
        old.setattr(indexer_module, "composite_to_rgb", _legacy_convert)
        backend = MultiVectorPixelBackend()
        layout_id = backend.layout_space_id("mean")
        store, idx = _make_indexer(db, backend)
        await idx.index_folders([str(root)])
        store.close()
    _strip_alpha_column(db)
    legacy = _snapshot_rows(db, layout_id)

    fresh_db = tmp_path / "fresh.db"
    store, idx = _make_indexer(fresh_db, MultiVectorPixelBackend())
    await idx.index_folders([str(root)])
    store.close()
    fresh = _snapshot_rows(fresh_db, layout_id)

    backend_v2 = MultiVectorPixelBackend()
    store, idx = _make_indexer(db, backend_v2)
    meta = store.get_file_meta(str(clear), layout_id)
    assert meta is not None
    # v2 read-only v1 reuse must not return stale unchecked vectors.
    assert (
        store.get_file_vector_by_sha256(
            path=str(clear), layout_space_id=layout_id, expected_sha256=meta.file_sha256
        )
        is None
    )
    v2_before = await idx.embed_paths([str(clear)], persist=False, binary=False)
    assert isinstance(v2_before, dict)
    assert v2_before["items"][0]["status"] == "ok"
    fresh_vec = np.frombuffer(fresh["clear.png"][0], dtype=np.float32)
    np.testing.assert_allclose(v2_before["items"][0]["vector"], fresh_vec, atol=1e-6)
    assert len(backend_v2.encoded) == 1

    # embed_images(persist=True) updates file_vectors without touching unit_vectors.
    await idx.embed_images([str(clear)], persist=True)
    mid = _snapshot_rows(db, layout_id)
    assert mid["clear.png"][0] == fresh["clear.png"][0]
    assert mid["clear.png"][4] == legacy["clear.png"][4]
    assert mid["clear.png"][2] == 1

    # Next index_folders refreshes unit_vectors and clears alpha_unchecked.
    await idx.index_folders([str(root)])
    after = _snapshot_rows(db, layout_id)
    assert after["clear.png"][2] == 0
    assert after["clear.png"][3] == fresh["clear.png"][3]
    assert after["clear.png"][4] == fresh["clear.png"][4]
    assert (
        store.get_file_vector_by_sha256(
            path=str(clear), layout_space_id=layout_id, expected_sha256=meta.file_sha256
        )
        is not None
    )
    # After clearing ephemeral cache, v2 embed_paths reuses the refreshed v1 row without encoding.
    store._conn.execute("DELETE FROM ephemeral_vectors")
    store._conn.commit()
    backend_v2.encoded.clear()
    v2_after = await idx.embed_paths([str(clear)], persist=False, binary=False)
    assert isinstance(v2_after, dict)
    assert v2_after["items"][0]["status"] == "ok"
    np.testing.assert_allclose(v2_after["items"][0]["vector"], fresh_vec, atol=1e-6)
    assert backend_v2.encoded == []
    store.close()


async def test_mid_probe_pause_and_step_bounded_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probing persists per chunk, pauses cleanly mid-probe, and supports ``steps=1`` resume."""
    root = tmp_path / "lib"
    root.mkdir()
    for i in range(4):
        Image.new("RGB", (16, 16), (i * 40, 100, 150)).save(root / f"a_opaque_{i}.png")
    Image.new("RGBA", (16, 16), (255, 0, 0, 0)).save(root / "z_clear_1.png")
    Image.new("RGBA", (16, 16), (0, 255, 0, 0)).save(root / "z_clear_2.png")

    db = tmp_path / "legacy.db"
    with monkeypatch.context() as old:
        old.setattr(transformers_backend, "composite_to_rgb", _legacy_convert)
        old.setattr(indexer_module, "composite_to_rgb", _legacy_convert)
        backend = SingleVectorPixelBackend()
        layout_id = backend.layout_space_id("mean")
        store, idx = _make_indexer(db, backend)
        await idx.index_folders([str(root)])
        store.close()
    _strip_alpha_column(db)

    fresh_db = tmp_path / "fresh.db"
    store, idx = _make_indexer(fresh_db, SingleVectorPixelBackend())
    await idx.index_folders([str(root)])
    store.close()
    fresh = _snapshot_rows(fresh_db, layout_id)

    monkeypatch.setattr(indexer_module, "_ALPHA_PROBE_CHUNK_SIZE", 2)
    probed_first: list[str] = []
    probed_second: list[str] = []
    active_log = probed_first
    orig_probe = indexer_module._probe_image_transparency

    def _spy_probe(*args: Any, **kwargs: Any) -> Literal["opaque", "refresh", "skip"]:
        active_log.append(Path(args[0]).name)
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(indexer_module, "_probe_image_transparency", _spy_probe)

    backend = SingleVectorPixelBackend()
    store, idx = _make_indexer(db, backend)
    barrier_calls = 0

    async def _pause_after_first_chunk() -> None:
        nonlocal barrier_calls
        barrier_calls += 1
        if barrier_calls == 2:
            idx.pause()

    idx.set_control_barrier(_pause_after_first_chunk)
    paused = await idx.index_folders([str(root)], steps=1, batch_size=1)
    assert paused["state"] == "paused"
    assert paused["remaining"] == 4
    assert len(probed_first) == 2
    remaining_unchecked = {Path(p).name for p in store.get_alpha_unchecked_paths(layout_id)}
    assert remaining_unchecked.isdisjoint(set(probed_first))
    assert len(remaining_unchecked) == 4

    # Resume runs with steps=1, batch_size=1: probes only the 4 remaining files, refreshes 1.
    idx.set_control_barrier(None)
    active_log = probed_second
    resumed = await idx.resume()
    assert resumed["resumed"] is True
    assert set(probed_second).isdisjoint(set(probed_first))
    assert len(probed_second) == 4
    assert resumed["indexed"] == 1
    assert len(store.get_alpha_unchecked_paths(layout_id)) == 1

    # Final index_folders finishes the second transparent image without re-probing opaque files.
    probed_third: list[str] = []
    active_log = probed_third
    final = await idx.index_folders([str(root)], steps=1, batch_size=1)
    assert final["indexed"] == 1
    assert final["remaining"] == 0
    assert len(probed_third) == 1
    assert store.get_alpha_unchecked_paths(layout_id) == set()
    refreshed = _snapshot_rows(db, layout_id)
    for name in ("z_clear_1.png", "z_clear_2.png"):
        assert refreshed[name][0] == fresh[name][0]
    store.close()


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def _malformed_palette_png_bytes(target_size: int) -> bytes:
    """Build a palette PNG (color_type=3) missing its PLTE chunk, padded to ``target_size``."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 3, 0, 0, 0))
    idat = _png_chunk(b"IDAT", zlib.compress(b"\x00\x00"))
    iend = _png_chunk(b"IEND", b"")
    raw = sig + ihdr + idat + iend
    if len(raw) < target_size:
        raw += b"\x00" * (target_size - len(raw))
    return raw[:target_size]


async def test_failure_row_and_corrupt_legacy_png_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed refreshes respect failure stamps; corrupt legacy PNGs route to ``file_failures``."""
    root = tmp_path / "lib"
    root.mkdir()
    clear = root / "clear.png"
    corrupt = root / "corrupt.png"
    bad_palette = root / "bad_palette.png"
    opaque = root / "opaque.png"
    Image.new("RGBA", (24, 24), (255, 0, 0, 0)).save(clear)
    Image.new("RGBA", (24, 24), (0, 0, 255, 0)).save(corrupt)
    Image.new("RGBA", (24, 24), (0, 255, 0, 0)).save(bad_palette)
    Image.new("RGB", (24, 24), (50, 100, 150)).save(opaque)

    db = tmp_path / "legacy.db"
    with monkeypatch.context() as old:
        old.setattr(transformers_backend, "composite_to_rgb", _legacy_convert)
        old.setattr(indexer_module, "composite_to_rgb", _legacy_convert)
        backend = FailingSingleVectorPixelBackend()
        layout_id = backend.layout_space_id("mean")
        store, idx = _make_indexer(db, backend)
        await idx.index_folders([str(root)])
        store.close()
    _strip_alpha_column(db)

    # Truncate corrupt.png while preserving size/mtime via same-length garbage after PNG header.
    orig_bytes = corrupt.read_bytes()
    orig_st = corrupt.stat()
    corrupt.write_bytes(orig_bytes[:24] + b"\x00" * (len(orig_bytes) - 24))
    os.utime(corrupt, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))

    # Replace bad_palette.png with a palette PNG missing PLTE (triggers Pillow AssertionError).
    bp_st = bad_palette.stat()
    bad_palette.write_bytes(_malformed_palette_png_bytes(bp_st.st_size))
    os.utime(bad_palette, ns=(bp_st.st_atime_ns, bp_st.st_mtime_ns))

    backend = FailingSingleVectorPixelBackend()
    backend.fail_names = {"clear.png"}
    store, idx = _make_indexer(db, backend)
    res = await idx.index_folders([str(root)])
    assert res["failed"] == 3
    assert str(clear) in res["errors"]
    assert str(corrupt) in res["errors"]
    assert str(bad_palette) in res["errors"]
    # Opaque row was verified and cleared; all failed files have failure stamps.
    assert str(opaque) not in store.get_alpha_unchecked_paths(layout_id)
    assert store.get_file_failure(str(clear), layout_id) is not None
    assert store.get_file_failure(str(corrupt), layout_id) is not None
    assert store.get_file_failure(str(bad_palette), layout_id) is not None

    # Re-running while unchanged neither probes nor retries the failed files.
    backend.fail_names.clear()
    backend.encoded.clear()
    probed: list[str] = []
    orig_probe = indexer_module._probe_image_transparency

    def _spy_probe(*args: Any, **kwargs: Any) -> Literal["opaque", "refresh", "skip"]:
        probed.append(Path(args[0]).name)
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(indexer_module, "_probe_image_transparency", _spy_probe)
    res2 = await idx.index_folders([str(root)])
    assert res2["indexed"] == 0
    assert res2["failed"] == 0
    assert probed == []
    assert backend.encoded == []

    # Modifying clear.png retries it and clears both file_failures and alpha_unchecked.
    Image.new("RGBA", (32, 32), (255, 0, 0, 0)).save(clear)
    res3 = await idx.index_folders([str(root)])
    assert res3["indexed"] == 1
    assert store.get_file_failure(str(clear), layout_id) is None
    assert str(clear) not in store.get_alpha_unchecked_paths(layout_id)
    store.close()


async def test_snapshot_race_symlink_swap_and_overlapping_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changed/symlinked files between walk and probe stay marked; overlapping roots probe once."""
    parent = tmp_path / "parent"
    child = parent / "child"
    child.mkdir(parents=True)
    outside = tmp_path / "outside.png"
    Image.new("RGBA", (24, 24), (255, 0, 0, 0)).save(outside)

    changed = child / "changed.png"
    swapped = child / "swapped.png"
    clear = child / "clear.png"
    Image.new("RGB", (24, 24), (10, 20, 30)).save(changed)
    Image.new("RGB", (24, 24), (40, 50, 60)).save(swapped)
    Image.new("RGBA", (24, 24), (255, 0, 0, 0)).save(clear)

    db = tmp_path / "legacy.db"
    with monkeypatch.context() as old:
        old.setattr(transformers_backend, "composite_to_rgb", _legacy_convert)
        old.setattr(indexer_module, "composite_to_rgb", _legacy_convert)
        backend = SingleVectorPixelBackend()
        layout_id = backend.layout_space_id("mean")
        store, idx = _make_indexer(db, backend)
        await idx.index_folders([str(parent)])
        store.close()
    _strip_alpha_column(db)

    probed: list[str] = []
    orig_probe = indexer_module._probe_image_transparency

    def _racy_probe(*args: Any, **kwargs: Any) -> Literal["opaque", "refresh", "skip"]:
        path = Path(args[0])
        probed.append(path.name)
        if path == changed:
            # Mutate size on changed.png right before opening it.
            Image.new("RGB", (40, 40), (10, 20, 30)).save(changed)
        elif path == swapped:
            # Replace swapped.png with a symlink to outside right before opening it.
            swapped.unlink()
            swapped.symlink_to(outside)
        return orig_probe(*args, **kwargs)

    monkeypatch.setattr(indexer_module, "_probe_image_transparency", _racy_probe)

    backend = SingleVectorPixelBackend()
    store, idx = _make_indexer(db, backend)
    # Pass overlapping roots [parent, child] — each file must be probed and encoded at most once.
    res = await idx.index_folders([str(parent), str(child)])
    assert res["failed"] == 0
    assert sorted(probed) == ["changed.png", "clear.png", "swapped.png"]
    assert backend.encoded == [str(clear)]
    unchecked = store.get_alpha_unchecked_paths(layout_id)
    assert str(changed) in unchecked
    assert str(swapped) in unchecked
    assert str(clear) not in unchecked
    store.close()
