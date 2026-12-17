"""Damaged and very large images still embed: Pillow's defaults left them out of the index."""

from __future__ import annotations

import io
import sqlite3
import struct
import threading
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageFile

from media_index import imaging
from media_index.backend import StubImageBackend
from media_index.documents import should_attempt_ocr_image
from media_index.gpu_manager import GpuResourceManager
from media_index.indexer import MediaIndexer
from media_index.store import MediaIndexStore
from media_index.transformers_backend import TransformersLayoutBackend

#: Dimensions of the photo that failed with "Image size (199065600 pixels) exceeds limit".
_HUGE_SIZE = (11520, 17280)


def _gradient() -> np.ndarray:
    y, x = np.mgrid[0:96, 0:64]
    return np.stack([x * 4, y * 2, (x + y) % 256], axis=-1).astype(np.uint8)


def _jpeg(pixels: np.ndarray, *, progressive: bool = False, subsampling: int = -1) -> bytes:
    """JPEG bytes; ``subsampling`` -1 is libjpeg's default 4:2:0, 0 is 4:4:4."""
    buf = io.BytesIO()
    Image.fromarray(pixels).save(
        buf, format="JPEG", quality=95, progressive=progressive, subsampling=subsampling
    )
    return buf.getvalue()


def _scan_data_start(raw: bytes) -> int:
    sos = raw.index(b"\xff\xda")
    return sos + 2 + int.from_bytes(raw[sos + 2 : sos + 4], "big")


def _truncated_jpeg() -> bytes:
    """A download cut off before its last bytes: "image file is truncated"."""
    return _jpeg(_gradient())[:-16]


def _stray_marker_jpeg() -> bytes:
    """A stray ``FF CD`` marker mid-scan, as in the failing file: "broken data stream"."""
    raw = _jpeg(_gradient())
    scan_start = _scan_data_start(raw)
    mid = scan_start + (len(raw) - 2 - scan_start) // 2
    return raw[:mid] + b"\xff\xcd" + raw[mid:]


def _jpeg_cut_in_scan_data(scan_bytes: int) -> Callable[[], bytes]:
    """A JPEG cut early in its scan: tolerance would decode libjpeg's fill, not the picture."""

    def make() -> bytes:
        raw = _jpeg(_gradient())
        return raw[: _scan_data_start(raw) + scan_bytes]

    return make


def _progressive_jpeg_with_bad_scan() -> bytes:
    """libjpeg fails before writing a row, so tolerance would return a black frame."""
    raw = bytearray(_jpeg(_gradient(), progressive=True))
    second_scan = raw.index(b"\xff\xda", raw.index(b"\xff\xda") + 2)
    raw[second_scan + 4 : second_scan + 6] = b"\x77\x77"  # a component that does not exist
    return bytes(raw)


def _jpeg_declaring(
    size: tuple[int, int], *, gray: bool = False, progressive: bool = False, subsampling: int = -1
) -> bytes:
    """A small JPEG whose frame header declares ``size``; Pillow sizes images from it."""
    pixels = _gradient()[..., 0] if gray else _gradient()
    raw = bytearray(_jpeg(pixels, progressive=progressive, subsampling=subsampling))
    sof = raw.index(b"\xff\xc2" if progressive else b"\xff\xc0")
    width, height = size
    raw[sof + 5 : sof + 9] = height.to_bytes(2, "big") + width.to_bytes(2, "big")
    return bytes(raw)


def _png_declaring(size: tuple[int, int]) -> bytes:
    """A small PNG whose IHDR declares ``size``, with its checksum updated."""
    buf = io.BytesIO()
    Image.fromarray(_gradient()).save(buf, format="PNG")
    raw = bytearray(buf.getvalue())
    width, height = size
    raw[16:24] = width.to_bytes(4, "big") + height.to_bytes(4, "big")
    raw[29:33] = zlib.crc32(bytes(raw[12:29])).to_bytes(4, "big")
    return bytes(raw)


def _png_cut_in_half() -> bytes:
    """Half the rows of a PNG; its decoder leaves the rest black, unlike libjpeg's fill."""
    noise = np.random.default_rng(0).integers(0, 256, (96, 64, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noise).save(buf, format="PNG")
    raw = buf.getvalue()
    return raw[: len(raw) // 2]


def _ico_holding(png: bytes) -> bytes:
    """An icon whose one entry is ``png``; Pillow decodes the entry while opening the icon."""
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png), 6 + 16)
    return header + entry + png


DAMAGED: dict[str, Callable[[], bytes]] = {
    "truncated": _truncated_jpeg,
    "stray_marker": _stray_marker_jpeg,
}
UNRECOVERABLE: dict[str, tuple[Callable[[], bytes], str]] = {
    "cut_before_scan_data": (
        _jpeg_cut_in_scan_data(0),
        "image file is truncated (0 bytes not processed)",
    ),
    "cut_after_8_scan_bytes": (
        _jpeg_cut_in_scan_data(8),
        "image file is truncated (8 bytes not processed)",
    ),
    "progressive_bad_scan": (
        _progressive_jpeg_with_bad_scan,
        "broken data stream when reading image file",
    ),
    "png_cut_in_half": (_png_cut_in_half, "image file is truncated"),
}


@pytest.fixture
def qwen_backend(monkeypatch: pytest.MonkeyPatch) -> TransformersLayoutBackend:
    monkeypatch.setattr(
        "media_index.transformers_backend._require_torch_and_transformers",
        lambda: (SimpleNamespace(), SimpleNamespace()),
    )
    return TransformersLayoutBackend(
        family="qwen3_vl",
        dim=16,
        model_factory=lambda _dev, _dtype: None,
        processor_factory=lambda: None,
        supports_gpu_override=False,
    )


@pytest.mark.parametrize("make", DAMAGED.values(), ids=DAMAGED.keys())
def test_backend_decodes_damaged_jpeg(
    qwen_backend: TransformersLayoutBackend, make: Callable[[], bytes]
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", make())])
    assert errors == {}
    assert [key for key, _ in decoded] == ["img"]


def test_stray_marker_jpeg_keeps_the_rows_before_the_damage(
    qwen_backend: TransformersLayoutBackend,
) -> None:
    rgb = np.asarray(qwen_backend.decode_image_rgb(_stray_marker_jpeg()), dtype=np.float32)
    top = slice(0, 32)
    assert np.abs(rgb[top] - _gradient()[top]).mean() < 2.0


@pytest.mark.parametrize(("make", "error"), UNRECOVERABLE.values(), ids=UNRECOVERABLE.keys())
def test_backend_refuses_damaged_jpeg_with_nothing_recoverable(
    qwen_backend: TransformersLayoutBackend, make: Callable[[], bytes], error: str
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", make())])
    assert decoded == []
    assert errors == {"img": error}


def test_backend_decodes_intact_blank_image(qwen_backend: TransformersLayoutBackend) -> None:
    decoded, errors = qwen_backend._decode_images_batch(
        [("img", _jpeg(np.zeros((96, 64, 3), dtype=np.uint8)))]
    )
    assert errors == {}
    assert [key for key, _ in decoded] == ["img"]


def test_decodes_outside_embedding_stay_strict() -> None:
    assert not ImageFile.LOAD_TRUNCATED_IMAGES
    with Image.open(io.BytesIO(_truncated_jpeg())) as img, pytest.raises(OSError):
        img.load()


def test_damage_tolerance_holds_only_on_the_thread_retrying() -> None:
    tolerant = threading.Event()
    finish = threading.Event()
    sizes: list[tuple[int, int]] = []

    def retry() -> None:
        with imaging._TOLERATE_DAMAGE.raised():
            with Image.open(io.BytesIO(_truncated_jpeg())) as img:
                img.load()
                sizes.append(img.size)
            tolerant.set()
            finish.wait(timeout=30)

    thread = threading.Thread(target=retry)
    thread.start()
    try:
        assert tolerant.wait(timeout=30)
        with Image.open(io.BytesIO(_truncated_jpeg())) as img, pytest.raises(OSError):
            img.load()
    finally:
        finish.set()
        thread.join()
    assert sizes == [(64, 96)]


def test_backend_decodes_huge_jpeg_at_reduced_scale(
    qwen_backend: TransformersLayoutBackend,
) -> None:
    assert qwen_backend.decode_image_rgb(_jpeg_declaring(_HUGE_SIZE)).size == (5760, 8640)


@pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")
@pytest.mark.parametrize(
    ("stored", "decoded"),
    [
        (
            (10_000, imaging.MAX_DECODE_PIXELS // 10_000),
            (10_000, imaging.MAX_DECODE_PIXELS // 10_000),
        ),
        (_HUGE_SIZE, (5760, 8640)),
        ((20_000, 23_000), (10_000, 11_500)),
    ],
)
def test_jpegs_over_the_decode_limit_decode_at_half_scale(
    stored: tuple[int, int], decoded: tuple[int, int]
) -> None:
    with imaging._open_reduced(_jpeg_declaring(stored)) as img:
        assert img.size == decoded


@pytest.mark.parametrize(
    "raw",
    [
        # libjpeg buffers a progressive JPEG's coefficients at stored size: 2.7 GB here.
        pytest.param(_jpeg_declaring((30_000, 30_000), progressive=True), id="progressive"),
        # Fits at half scale, but its 4:4:4 coefficients, 2.8 GB, are over the budget.
        pytest.param(_jpeg_declaring((20_000, 23_000), subsampling=0), id="coefficients"),
        # Within the coefficient budget, but 13377x13378 at half scale is over the pixel limit.
        pytest.param(_jpeg_declaring((26_753, 26_755), gray=True), id="half_scale"),
    ],
)
def test_jpegs_over_what_a_half_scale_decode_may_use_are_refused(raw: bytes) -> None:
    with pytest.raises(Image.DecompressionBombError, match="could be decompression bomb"):
        imaging.open_image_for_embedding(raw)


def test_decodes_over_the_limit_are_refused_unless_a_jpeg_can_shrink() -> None:
    huge_jpeg = _jpeg_declaring(_HUGE_SIZE)
    assert imaging.image_size(huge_jpeg) == _HUGE_SIZE
    with pytest.raises(Image.DecompressionBombError):
        imaging.open_image(huge_jpeg)
    with pytest.raises(Image.DecompressionBombError):
        imaging.open_image_for_embedding(_png_declaring((14_000, 14_000)))


@pytest.mark.parametrize(
    "read",
    [imaging.image_size, imaging.open_image, imaging.open_image_for_embedding],
    ids=["image_size", "open_image", "open_image_for_embedding"],
)
def test_formats_decoded_while_opening_keep_pillows_limit(read: Callable[[bytes], object]) -> None:
    with pytest.raises(Image.DecompressionBombError):
        read(_ico_holding(_png_declaring((15_000, 15_000))))


def test_images_over_the_decode_limit_skip_ocr() -> None:
    assert should_attempt_ocr_image(_jpeg_declaring((640, 480)), min_std=0.0)
    assert not should_attempt_ocr_image(_jpeg_declaring(_HUGE_SIZE), min_std=0.0)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[MediaIndexStore]:
    store = MediaIndexStore(tmp_path / "index.db")
    yield store
    store.close()


def _stub_indexer(store: MediaIndexStore) -> MediaIndexer:
    backend = StubImageBackend(dim=32, peak_vram_mib=0, simulate_gpu=False)
    gpu = GpuResourceManager(
        peak_vram_mib=0,
        unload_callback=backend.unload_gpu,
        is_gpu_resident=lambda: backend.gpu_resident,
        supports_gpu=False,
    )
    return MediaIndexer(store=store, backend=backend, gpu=gpu)


async def test_indexer_embeds_damaged_and_huge_jpegs(
    tmp_path: Path, store: MediaIndexStore
) -> None:
    root = tmp_path / "photos"
    root.mkdir()
    files = {
        "truncated.jpg": _truncated_jpeg(),
        "stray_marker.jpg": _stray_marker_jpeg(),
        "huge.jpg": _jpeg_declaring(_HUGE_SIZE),
    }
    for name, raw in files.items():
        (root / name).write_bytes(raw)

    res = await _stub_indexer(store).index_folders([str(root)])

    assert res["errors"] == {}
    assert res["indexed"] == len(files)
    assert store.list_file_failures() == {}


async def test_failures_recorded_under_pillow_defaults_are_retried_once(tmp_path: Path) -> None:
    """Unchanged files that failed are skipped, so the store forgets the errors now decoded."""
    root = (tmp_path / "photos").resolve()
    root.mkdir()
    damaged = root / "truncated.jpg"
    damaged.write_bytes(_truncated_jpeg())
    corrupt = root / "stray_marker.jpg"
    corrupt.write_bytes(_stray_marker_jpeg())
    huge = root / "huge.jpg"
    huge.write_bytes(_jpeg_declaring(_HUGE_SIZE))
    unreadable = root / "unreadable.jpg"
    unreadable.write_bytes(b"not an image")
    db = tmp_path / "index.db"
    layout_id = StubImageBackend(dim=32).layout_space_id("mean")

    def record(store: MediaIndexStore, path: Path, error: str) -> None:
        st = path.stat()
        store.record_file_failure(
            path=str(path),
            root_path=str(root),
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            layout_space_id=layout_id,
            error=error,
        )

    store = MediaIndexStore(db)
    record(store, damaged, "image file is truncated (16 bytes not processed)")
    record(store, corrupt, "broken data stream when reading image file")
    record(
        store,
        huge,
        "Image size (199065600 pixels) exceeds limit of 178956970 pixels, "
        "could be decompression bomb DOS attack.",
    )
    record(store, unreadable, "cannot identify image file")
    store.close()
    # The database predates the retry, as every index built before this policy does.
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM store_meta WHERE key = 'image_decode_policy_v1'")

    store = MediaIndexStore(db)
    try:
        res = await _stub_indexer(store).index_folders([str(root)])
        assert res["indexed"] == 3
        assert store.list_file_failures() == {str(unreadable): "cannot identify image file"}
        # Failures recorded after the retry stay recorded.
        record(store, damaged, "image file is truncated")
    finally:
        store.close()
    store = MediaIndexStore(db)
    try:
        assert str(damaged) in store.list_file_failures()
    finally:
        store.close()
