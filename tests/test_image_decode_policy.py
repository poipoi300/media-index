"""Damaged and very large images still embed: Pillow's defaults left them out of the index."""

from __future__ import annotations

import io
import re
import sqlite3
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


def _scan_data_start(raw: bytes, scan: int = 0) -> int:
    """Offset of the entropy-coded data of the JPEG's scan numbered ``scan`` from 0."""
    sos = [m.start() for m in re.finditer(rb"\xff\xda", raw)][scan]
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
    return _with_frame_size(
        _jpeg(pixels, progressive=progressive, subsampling=subsampling),
        size,
        sof=b"\xff\xc2" if progressive else b"\xff\xc0",
    )


def _with_frame_size(raw: bytes, size: tuple[int, int], *, sof: bytes = b"\xff\xc0") -> bytes:
    """JPEG bytes with the frame header, marked by ``sof``, declaring ``size``."""
    at = raw.index(sof)
    width, height = size
    return raw[: at + 5] + height.to_bytes(2, "big") + width.to_bytes(2, "big") + raw[at + 9 :]


def _with_sampling_factors(raw: bytes, factors: int) -> bytes:
    """Baseline JPEG bytes whose frame header gives every component the byte ``factors``."""
    at = raw.index(b"\xff\xc0")
    header = bytearray(raw[at : at + 10 + 3 * raw[at + 9]])
    header[11::3] = bytes([factors]) * raw[at + 9]
    return raw[:at] + bytes(header) + raw[at + len(header) :]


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


def _blank_jpeg(size: tuple[int, int]) -> bytes:
    """An intact mid-grey JPEG of any size: the scan data of one 4:2:0 MCU, repeated.

    Every MCU of a uniform mid-grey picture codes the same 32 bits with libjpeg's standard
    tables, so a JPEG too large to encode in a test is still built cheaply and whole.
    """
    tile = _jpeg(np.full((16, 16, 3), 128, dtype=np.uint8))
    start = _scan_data_start(tile)
    mcu = tile[start:-2]
    assert len(mcu) == 4
    width, height = size
    mcus = -(-width // 16) * -(-height // 16)
    return _with_frame_size(tile[:start] + mcu * mcus + b"\xff\xd9", size)


def _picture() -> np.ndarray:
    """A 640x480 product shot: an object over a white backdrop, which fills the top 90 rows."""
    y, x = np.mgrid[0:480, 0:640]
    pixels = np.full((480, 640, 3), 255, dtype=np.uint8)
    obj = (x - 320) ** 2 / 195**2 + (y - 240) ** 2 / 150**2 < 1
    pixels[obj] = np.stack([x * 255 // 639, y * 255 // 479, (x * y // 97) % 256], axis=-1)[obj]
    return pixels


def _picture_jpeg(
    *,
    height: int = 480,
    progressive: bool = False,
    subsampling: int = -1,
    optimize: bool = False,
    restart_marker_rows: int = 0,
) -> bytes:
    """The top ``height`` rows of the picture as a JPEG."""
    buf = io.BytesIO()
    Image.fromarray(_picture()[:height]).save(
        buf,
        format="JPEG",
        quality=95,
        progressive=progressive,
        subsampling=subsampling,
        optimize=optimize,
        restart_marker_rows=restart_marker_rows,
    )
    return buf.getvalue()


def _picture_ending_after_rows(
    rows: int,
    *,
    height: int = 480,
    subsampling: int = -1,
    optimize: bool = False,
    keep_restart: bool = False,
    end_marker: bool = True,
    restart_intervals: bool = True,
    zero_padded: bool = False,
) -> Callable[[], bytes]:
    """The picture with scan data for its first ``rows`` rows, then an end-of-image marker.

    A restart marker closes each MCU row's data, so the cut falls exactly after ``rows`` rows,
    before that marker or, with ``keep_restart``, after it. Without ``restart_intervals`` the
    cut falls where the data of a picture ``rows`` high ends, less its last byte, which also
    holds the first bits of the next row. Without ``end_marker`` the file stops there, as a
    download cut off; with ``zero_padded``, zero bytes to the picture's full length follow
    instead of the marker.
    """

    def make() -> bytes:
        raw = _picture_jpeg(
            height=height,
            subsampling=subsampling,
            optimize=optimize,
            restart_marker_rows=1 if restart_intervals else 0,
        )
        start = _scan_data_start(raw)
        if restart_intervals:
            restarts = [start + m.start() for m in re.finditer(rb"\xff[\xd0-\xd7]", raw[start:])]
            mcu_height = 8 if subsampling == 0 else 16
            cut = restarts[rows // mcu_height - 1] + (2 if keep_restart else 0)
        else:
            assert not optimize, "optimized tables differ between the two pictures"
            top = _picture_jpeg(height=rows, subsampling=subsampling)
            cut = start + len(top) - _scan_data_start(top) - len(b"\xff\xd9") - 1
        return raw[:cut] + _after_cut(raw, cut, end_marker=end_marker, zero_padded=zero_padded)

    return make


def _after_cut(raw: bytes, cut: int, *, end_marker: bool, zero_padded: bool) -> bytes:
    """What follows JPEG ``raw`` cut at ``cut``: zeros to its length, its end marker, or none."""
    if zero_padded:
        return bytes(len(raw) - cut)
    return b"\xff\xd9" if end_marker else b""


def _picture_ending_after_scan_bytes(
    scan_bytes: int,
    *,
    progressive: bool = False,
    subsampling: int = -1,
    scan: int = 0,
    end_marker: bool = True,
    zero_padded: bool = False,
) -> Callable[[], bytes]:
    """The picture cut ``scan_bytes`` into its scan numbered ``scan``, then an end-of-image marker.

    Without ``end_marker`` the file stops there, as a download cut off; with ``zero_padded``,
    zero bytes to the picture's full length follow instead of the marker.
    """

    def make() -> bytes:
        raw = _picture_jpeg(progressive=progressive, subsampling=subsampling)
        cut = _scan_data_start(raw, scan) + scan_bytes
        return raw[:cut] + _after_cut(raw, cut, end_marker=end_marker, zero_padded=zero_padded)

    return make


def _gradient_over_black_rows_cut_in_second_scan(*, end_marker: bool = True) -> bytes:
    """A progressive gradient over 40 black rows, cut 64 bytes into its second scan.

    Its last row is one colour and its top rows have detail that a probe's zero bytes would
    change, unlike the picture's white backdrop, so only the single-scan rule keeps it. An
    end-of-image marker follows unless ``end_marker`` is false.
    """
    y, x = np.mgrid[0:480, 0:640]
    pixels = np.stack([x * 255 // 639, y * 255 // 479, (x + y) % 256], axis=-1).astype(np.uint8)
    pixels[440:] = 0
    raw = _jpeg(pixels, progressive=True)
    return raw[: _scan_data_start(raw, 1) + 64] + (b"\xff\xd9" if end_marker else b"")


def _first_band_over_grey() -> np.ndarray:
    """A 640x480 picture: a band of 32 rows of gradients over mid-grey, libjpeg's fill colour."""
    y, x = np.mgrid[0:32, 0:640]
    pixels = np.full((480, 640, 3), 128, dtype=np.uint8)
    pixels[:32] = np.stack([x * 255 // 639, y * 8, (x + y) % 256], axis=-1)
    return pixels


def _fill_below_first_band() -> bytes:
    return _jpeg(_first_band_over_grey())


def _fill_byte_before_restart() -> bytes:
    """An intact JPEG with a fill byte, which decoders skip, before its first restart marker."""
    buf = io.BytesIO()
    Image.fromarray(_first_band_over_grey()).save(buf, format="JPEG", restart_marker_rows=1)
    raw = buf.getvalue()
    start = _scan_data_start(raw)
    restart = re.search(rb"\xff[\xd0-\xd7]", raw[start:])
    assert restart is not None
    return raw[: start + restart.start()] + b"\xff" + raw[start + restart.start() :]


def _stray_segment_after_rows(marker: int, rows: int) -> Callable[[], bytes]:
    """The picture with a stray ``marker`` before the restart marker after its first ``rows``.

    The 4:2:0 picture has one restart interval per 16 rows. libjpeg reads the marker as a
    segment whose length runs past the file's end: it stops at a bogus Huffman table with an
    error, and waits for the rest of a comment or APP segment, keeping the rows decoded so far.
    """

    def make() -> bytes:
        raw = _picture_jpeg(restart_marker_rows=1)
        start = _scan_data_start(raw)
        restarts = [start + m.start() for m in re.finditer(rb"\xff[\xd0-\xd7]", raw[start:])]
        at = restarts[rows // 16 - 1]
        return raw[:at] + bytes((0xFF, marker, 0xFF, 0xFF)) + raw[at:]

    return make


ENDING_IN_FIRST_BAND: dict[str, Callable[[], bytes]] = {
    "32_rows": _picture_ending_after_rows(32),
    "32_rows_444": _picture_ending_after_rows(32, subsampling=0),
    # The tables' first codes mean "no change", which decodes as the fill after a restart.
    "32_rows_optimized_tables": _picture_ending_after_rows(32, optimize=True),
    "32_rows_and_restart_marker": _picture_ending_after_rows(32, optimize=True, keep_restart=True),
    "16_of_48_rows": _picture_ending_after_rows(16, height=48),
    "8_scan_bytes": _picture_ending_after_scan_bytes(8),
    "progressive_8_scan_bytes": _picture_ending_after_scan_bytes(8, progressive=True),
    "progressive_no_scan_data": _picture_ending_after_scan_bytes(0, progressive=True),
    "stray_comment_after_32_rows": _stray_segment_after_rows(0xFE, 32),
    "stray_app_segment_after_32_rows": _stray_segment_after_rows(0xE1, 32),
    # A small picture's scan data in a huge frame, decoded at half scale.
    "huge": lambda: _jpeg_declaring(_HUGE_SIZE),
}


def _stray_marker_after_first_band() -> bytes:
    """The picture with a stray ``FF CD`` marker before the restart marker of its row 32.

    libjpeg stops at the stray marker with an error, but chroma upsampling blends the fill into
    row 31 and the MCU it decodes from zero bits, so the bands below differ from the fill. Read
    as a segment, the stray marker's length would be the restart marker, past the file's end.
    """
    raw = _picture_jpeg(restart_marker_rows=1)
    start = _scan_data_start(raw)
    restarts = [start + m.start() for m in re.finditer(rb"\xff[\xd0-\xd7]", raw[start:])]
    return raw[: restarts[1]] + b"\xff\xcd" + raw[restarts[1] :]


def _corrupt_byte_in_first_band(*, cut_off: bool) -> bytes:
    """The picture, with restart markers, whose data for rows 16 to 31 holds a stray ``FF 5A``.

    libjpeg loses that restart interval only: it skips the invalid marker to the next restart
    marker and decodes the rest. With ``cut_off`` the file stops at three quarters of its data.
    """
    raw = _picture_jpeg(restart_marker_rows=1)
    start = _scan_data_start(raw)
    restarts = [start + m.start() for m in re.finditer(rb"\xff[\xd0-\xd7]", raw[start:])]
    at = (restarts[0] + restarts[1]) // 2
    damaged = raw[:at] + b"\xff\x5a" + raw[at:]
    return damaged[: len(damaged) * 3 // 4] if cut_off else damaged


#: Downloads of the picture cut off with no data past its first band: "image file is truncated".
CUT_OFF_IN_FIRST_BAND: dict[str, Callable[[], bytes]] = {
    "32_rows": _picture_ending_after_rows(32, end_marker=False),
    "32_rows_444": _picture_ending_after_rows(32, subsampling=0, end_marker=False),
    "32_rows_optimized_tables": _picture_ending_after_rows(32, optimize=True, end_marker=False),
    "32_rows_and_restart_marker": _picture_ending_after_rows(
        32, optimize=True, keep_restart=True, end_marker=False
    ),
    "32_rows_444_and_restart_marker": _picture_ending_after_rows(
        32, subsampling=0, keep_restart=True, end_marker=False
    ),
    "8_scan_bytes": _picture_ending_after_scan_bytes(8, end_marker=False),
    "32_rows_no_restarts": _picture_ending_after_rows(
        32, restart_intervals=False, end_marker=False
    ),
    # libjpeg decodes the zeros as more MCUs, coded with the tables' first codes.
    "32_rows_zero_padded": _picture_ending_after_rows(32, zero_padded=True),
    "32_rows_no_restarts_zero_padded": _picture_ending_after_rows(
        32, restart_intervals=False, zero_padded=True
    ),
    "8_scan_bytes_zero_padded": _picture_ending_after_scan_bytes(8, zero_padded=True),
    "progressive_8_scan_bytes_zero_padded": _picture_ending_after_scan_bytes(
        8, progressive=True, zero_padded=True
    ),
}
#: The picture whose data stops past its first band: the rows it holds are worth embedding.
ENDING_PAST_FIRST_BAND: dict[str, Callable[[], bytes]] = {
    "360_rows_444": _picture_ending_after_rows(360, subsampling=0),
    "48_rows": _picture_ending_after_rows(48),
    "48_rows_cut_off": _picture_ending_after_rows(48, end_marker=False),
    "48_rows_444_cut_off": _picture_ending_after_rows(48, subsampling=0, end_marker=False),
    "stray_comment_after_48_rows": _stray_segment_after_rows(0xFE, 48),
    "stray_huffman_table_after_48_rows": _stray_segment_after_rows(0xC4, 48),
    "corrupt_byte_in_first_band": lambda: _corrupt_byte_in_first_band(cut_off=False),
    "corrupt_byte_in_first_band_cut_off": lambda: _corrupt_byte_in_first_band(cut_off=True),
    "360_rows_444_no_restarts_zero_padded": _picture_ending_after_rows(
        360, subsampling=0, restart_intervals=False, zero_padded=True
    ),
    "48_rows_no_restarts_zero_padded": _picture_ending_after_rows(
        48, restart_intervals=False, zero_padded=True
    ),
}
#: Progressive pictures whose data stops early in their second scan. Every scan covers all the
#: picture's rows, so the first holds them all, coarsely.
CUT_IN_A_LATER_SCAN: dict[str, Callable[[], bytes]] = {
    "at_its_start": _picture_ending_after_scan_bytes(0, progressive=True, scan=1),
    "at_its_start_cut_off": _picture_ending_after_scan_bytes(
        0, progressive=True, scan=1, end_marker=False
    ),
    "over_black_rows": _gradient_over_black_rows_cut_in_second_scan,
    "over_black_rows_cut_off": lambda: _gradient_over_black_rows_cut_in_second_scan(
        end_marker=False
    ),
}
#: Intact JPEGs whose rows below the first band are libjpeg's fill.
FILL_COLOURED: dict[str, Callable[[], bytes]] = {
    "grey": lambda: _jpeg(np.full((480, 640, 3), 128, dtype=np.uint8)),
    "grey_progressive": lambda: _jpeg(
        np.full((480, 640, 3), 128, dtype=np.uint8), progressive=True
    ),
    "grey_huge": lambda: _blank_jpeg(_HUGE_SIZE),
    "first_band_over_grey": _fill_below_first_band,
    "first_band_over_grey_then_trailing_data": lambda: _fill_below_first_band() + bytes(4096),
    "first_band_over_grey_with_fill_byte": _fill_byte_before_restart,
}


def _mpo() -> bytes:
    """The picture and its mirror image as a multi-picture file, as stereo cameras write them."""
    buf = io.BytesIO()
    pictures = [Image.fromarray(_picture()), Image.fromarray(_picture()[:, ::-1].copy())]
    pictures[0].save(buf, format="MPO", save_all=True, append_images=pictures[1:])
    return buf.getvalue()


def _mpo_cut_in_its_second_picture_zero_padded() -> bytes:
    """The multi-picture file cut halfway through its second picture, then zeros to its length."""
    raw = _mpo()
    second = raw.index(b"\xff\xd9") + 2
    cut = (second + len(raw)) // 2
    return raw[:cut] + bytes(len(raw) - cut)


#: A JPEG, and a file holding it followed by bytes no decoder reads, ending in zero bytes.
WITH_TRAILING_DATA: dict[str, tuple[Callable[[], bytes], Callable[[], bytes]]] = {
    "app_data_ending_in_zeros": (
        _picture_jpeg,
        lambda: _picture_jpeg() + b"trailer of an app\x00\x01" + bytes(64),
    ),
    "mpo_then_zeros": (_mpo, lambda: _mpo() + bytes(4096)),
    "mpo_cut_in_its_second_picture_zero_padded": (
        _mpo,
        _mpo_cut_in_its_second_picture_zero_padded,
    ),
}


DAMAGED: dict[str, Callable[[], bytes]] = {
    "truncated": _truncated_jpeg,
    "stray_marker": _stray_marker_jpeg,
}
UNRECOVERABLE: dict[str, tuple[Callable[[], bytes], str]] = {
    # Its scan header ends in a zero byte, which is read as padding: the header is cut off too.
    "cut_before_scan_data": (_jpeg_cut_in_scan_data(0), "Truncated File Read"),
    "cut_after_8_scan_bytes": (
        _jpeg_cut_in_scan_data(8),
        "image file is truncated (8 bytes not processed)",
    ),
    "stray_marker_after_first_band": (
        _stray_marker_after_first_band,
        "broken data stream when reading image file",
    ),
    "stray_huffman_table_after_first_band": (
        _stray_segment_after_rows(0xC4, 32),
        "broken data stream when reading image file",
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


@pytest.mark.parametrize("make", ENDING_IN_FIRST_BAND.values(), ids=ENDING_IN_FIRST_BAND.keys())
def test_backend_refuses_jpeg_whose_scan_data_ends_in_its_first_band(
    qwen_backend: TransformersLayoutBackend, make: Callable[[], bytes]
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", make())])
    assert decoded == []
    assert errors == {"img": imaging.SCAN_DATA_ENDS_EARLY}


@pytest.mark.parametrize("make", CUT_OFF_IN_FIRST_BAND.values(), ids=CUT_OFF_IN_FIRST_BAND.keys())
def test_backend_refuses_jpeg_cut_off_in_its_first_band(
    qwen_backend: TransformersLayoutBackend, make: Callable[[], bytes]
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", make())])
    assert decoded == []
    assert list(errors) == ["img"]
    assert re.fullmatch(r"image file is truncated \(\d+ bytes not processed\)", errors["img"])


@pytest.mark.parametrize("make", ENDING_PAST_FIRST_BAND.values(), ids=ENDING_PAST_FIRST_BAND.keys())
def test_backend_decodes_jpeg_whose_scan_data_ends_past_its_first_band(
    qwen_backend: TransformersLayoutBackend, make: Callable[[], bytes]
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", make())])
    assert errors == {}
    assert [key for key, _ in decoded] == ["img"]


@pytest.mark.parametrize("make", CUT_IN_A_LATER_SCAN.values(), ids=CUT_IN_A_LATER_SCAN.keys())
def test_backend_decodes_progressive_jpeg_cut_in_a_later_scan(
    qwen_backend: TransformersLayoutBackend, make: Callable[[], bytes]
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", make())])
    assert errors == {}
    assert [key for key, _ in decoded] == ["img"]


@pytest.mark.parametrize("make", FILL_COLOURED.values(), ids=FILL_COLOURED.keys())
def test_backend_decodes_intact_jpeg_coloured_like_the_fill(
    qwen_backend: TransformersLayoutBackend, make: Callable[[], bytes]
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", make())])
    assert errors == {}
    assert [key for key, _ in decoded] == ["img"]


@pytest.mark.parametrize(("jpeg", "file"), WITH_TRAILING_DATA.values(), ids=WITH_TRAILING_DATA)
def test_backend_decodes_jpeg_followed_by_data_as_the_jpeg_alone(
    qwen_backend: TransformersLayoutBackend,
    jpeg: Callable[[], bytes],
    file: Callable[[], bytes],
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", file())])
    assert errors == {}
    assert [key for key, _ in decoded] == ["img"]
    assert decoded[0][1].tobytes() == qwen_backend.decode_image_rgb(jpeg()).tobytes()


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
    assert qwen_backend.decode_image_rgb(_blank_jpeg(_HUGE_SIZE)).size == (5760, 8640)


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
        # A frame header zeroed past its size, as by a stretch of zeros inside the file.
        pytest.param(_with_sampling_factors(_jpeg_declaring(_HUGE_SIZE), 0), id="no_sampling"),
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
    with pytest.raises(Image.DecompressionBombError):
        imaging.image_size(_png_declaring((15_000, 15_000)))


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
        "huge.jpg": _blank_jpeg(_HUGE_SIZE),
    }
    for name, raw in files.items():
        (root / name).write_bytes(raw)

    res = await _stub_indexer(store).index_folders([str(root)])

    assert res["errors"] == {}
    assert res["indexed"] == len(files)
    assert store.list_file_failures() == {}


async def test_indexer_records_jpeg_whose_scan_data_ends_in_its_first_band(
    tmp_path: Path, store: MediaIndexStore
) -> None:
    root = (tmp_path / "photos").resolve()
    root.mkdir()
    early = root / "32_rows.jpg"
    early.write_bytes(_picture_ending_after_rows(32)())
    cut_off = root / "32_rows_cut_off.jpg"
    cut_off.write_bytes(_picture_ending_after_rows(32, end_marker=False)())
    zero_padded = root / "32_rows_zero_padded.jpg"
    zero_padded.write_bytes(
        _picture_ending_after_rows(32, restart_intervals=False, zero_padded=True)()
    )
    (root / "three_quarters.jpg").write_bytes(_picture_ending_after_rows(360, subsampling=0)())

    res = await _stub_indexer(store).index_folders([str(root)])

    assert res["indexed"] == 1
    assert store.list_file_failures() == {
        str(early): imaging.SCAN_DATA_ENDS_EARLY,
        str(cut_off): "image file is truncated (0 bytes not processed)",
        # The count of unread bytes is the same as for this cut left unpadded.
        str(zero_padded): "image file is truncated (5 bytes not processed)",
    }


async def test_failures_recorded_under_pillow_defaults_are_retried_once(tmp_path: Path) -> None:
    """Unchanged files that failed are skipped, so the store forgets the errors now decoded."""
    root = (tmp_path / "photos").resolve()
    root.mkdir()
    damaged = root / "truncated.jpg"
    damaged.write_bytes(_truncated_jpeg())
    corrupt = root / "stray_marker.jpg"
    corrupt.write_bytes(_stray_marker_jpeg())
    huge = root / "huge.jpg"
    huge.write_bytes(_blank_jpeg(_HUGE_SIZE))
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
