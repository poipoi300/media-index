"""Damaged and very large images still embed: Pillow's defaults left them out of the index."""

from __future__ import annotations

import io
import re
import sqlite3
import threading
import tracemalloc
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
    zero_hole: bool = False,
) -> Callable[[], bytes]:
    """The picture with scan data for its first ``rows`` rows, then an end-of-image marker.

    A restart marker closes each MCU row's data, so the cut falls exactly after ``rows`` rows,
    before that marker or, with ``keep_restart``, after it. Without ``restart_intervals`` the
    cut falls where the data of a picture ``rows`` high ends, less its last byte, which also
    holds the first bits of the next row. Without ``end_marker`` the file stops there, as a
    download cut off; with ``zero_padded``, zero bytes to the picture's full length follow
    instead of the marker; with ``zero_hole``, zero bytes then the picture's real tail.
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
        return raw[:cut] + _after_cut(
            raw, cut, end_marker=end_marker, zero_padded=zero_padded, zero_hole=zero_hole
        )

    return make


#: Bytes at the end of a file that a multi-part download fetched before it stopped.
_REAL_TAIL = 4096


def _after_cut(
    raw: bytes, cut: int, *, end_marker: bool, zero_padded: bool, zero_hole: bool = False
) -> bytes:
    """What follows JPEG ``raw`` cut at ``cut``: zeros to its length, its end marker, or none.

    With ``zero_hole``, zeros up to its last ``_REAL_TAIL`` bytes, then those bytes, as a
    download in several parts at once leaves a file it reserved at full size.
    """
    if zero_hole:
        return bytes(len(raw) - _REAL_TAIL - cut) + raw[-_REAL_TAIL:]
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
    zero_hole: bool = False,
    optimize: bool = False,
    restart_marker_rows: int = 0,
) -> Callable[[], bytes]:
    """The picture cut ``scan_bytes`` into its scan numbered ``scan``, then an end-of-image marker.

    Without ``end_marker`` the file stops there, as a download cut off; with ``zero_padded``,
    zero bytes to the picture's full length follow instead of the marker; with ``zero_hole``,
    zero bytes then the picture's real tail.
    """

    def make() -> bytes:
        raw = _picture_jpeg(
            progressive=progressive,
            subsampling=subsampling,
            optimize=optimize,
            restart_marker_rows=restart_marker_rows,
        )
        cut = _scan_data_start(raw, scan) + scan_bytes
        return raw[:cut] + _after_cut(
            raw, cut, end_marker=end_marker, zero_padded=zero_padded, zero_hole=zero_hole
        )

    return make


def _picture_cut_in_segment_before_scan(
    marker: int, scan: int, into: int, subsampling: int = -1, *, progressive: bool = True
) -> Callable[[], bytes]:
    """The picture cut ``into`` bytes into the last ``marker`` segment before scan ``scan``'s data.

    With ``marker`` 0xDA, the cut falls in that scan's own header. A download cut off there ends
    between two scans when the scan is not the first.
    """

    def make() -> bytes:
        raw = _picture_jpeg(progressive=progressive, subsampling=subsampling)
        segment = raw.rindex(bytes((0xFF, marker)), 0, _scan_data_start(raw, scan))
        return raw[: segment + into]

    return make


#: The gradient as a progressive arithmetic-coded JPEG, which Pillow cannot write, from
#: ``jpegtran -arithmetic -progressive``.
_ARITHMETIC_GRADIENT = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb00430002010101010102010101020202020204030202"
    "02020504040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a"
    "0affdb004301020202020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"
    "0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0affca00110800600040030122000211010311"
    "01ffcc000600100110ffda000c03010002100310000001ff00e68c2a70f93a19a600dc891b2be39ea20b640a"
    "b95b94cc8ff1aadefa01db08b8830a19d11297b860dfbe937e154979d44c5961981e053199da975acf8698df"
    "75aa1a3fba83f8e557e01a2833a57b9320d17e7ece828ec1accc21361e7fade8acffcc00041005ffda000801"
    "0100010502138eec40bf5953e1da0d73ac51d5a9ade752fbd25f21cd83cae9beac22fb3f46e9ef3681df2a07"
    "541df29dec9507541df29dec9507541d507541d507541d507541d50753789c95077ca81d4dec94dec9507537"
    "b2537b2541d8ffcc00041105ffda0008010301013f0116127161cb60913e4fbb1eebc5dbe853ed6c594e5b90"
    "8f84f72ee3e2e0ffcc00041105ffda0008010201013f012533acbeb8dfc4aaa0ffcc00041005ffda00080101"
    "00063f02a8ffcc00041005ffda0008010100013f211f55818d7bdbd7236dc930b0a3b45e3cca408b292f9056"
    "e69e1efbefb9a9263515a9c40ea0ffda000c030100020003000000104d1c3982174116cc623f3bba9a362558"
    "143cffcc00041105ffda0008010301013f10d32a2afb6f864228ffcc00041105ffda0008010201013f10ea98"
    "ffcc00041005ffda0008010100013f1027b55043482ddf752544faa41dfaf306c94c9b3c39335e3fb6b7018c"
    "25819bd4ad34a0862b552c8690ce7dcf522d5c020230a4249cd41d4ac1e6b0ad778fe2bcf40a915f1c1ebf2e"
    "ce40eab2c8c24fa8b49942e4b8041df28750ffd9"
)


#: One mid-grey 8x8 block as a sequential arithmetic-coded JPEG, from ``jpegtran -arithmetic``:
#: its scan codes no byte, as libjpeg's encoder leaves out the zero bytes that end its data.
_ARITHMETIC_GREY_BLOCK = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb00430002010101010102010101020202020204030202"
    "02020504040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a"
    "0affc9000b080008000801011100ffcc000600101005ffda0008010100003f00ffd9"
)
#: A 16x16 grey JPEG whose last block is mid-grey, sequential and arithmetic-coded with a restart
#: interval per block, from ``jpegtran -arithmetic -restart 1B``: its data ends with the restart
#: marker before that block, whose interval codes no byte.
_ARITHMETIC_EMPTY_LAST_INTERVAL = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb00430002010101010102010101020202020204030202"
    "02020504040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a"
    "0affc9000b080010001001011100ffcc000600101005ffdd00040001ffda0008010100003f00ff00de1acaf3"
    "2d4c10ceb1ebd055ffd0d2cb036b6cdf0862b508c8fa8ff12ad1273924d3511ff3f43e8b9f7b4e669ea6f77a"
    "22411708b8418b052ec3127ac2976a9734973f9823cc01dc48cf97ffd1d2a4908d896a6086758f5e82a8ffd2"
    "ffd9"
)
#: The gradient as a sequential arithmetic-coded JPEG with a restart interval per MCU row of 16
#: pixel rows, from ``jpegtran -arithmetic -restart 1``.
_ARITHMETIC_GRADIENT_WITH_RESTARTS = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb00430002010101010102010101020202020204030202"
    "02020504040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a"
    "0affdb004301020202020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"
    "0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0affc900110800600040030122000211010311"
    "01ffcc000a0010100501101105ffdd00040004ffda000c03010002110311003f00ff00f340affdd69bbf4594"
    "aa15ed9f21b09f44cd6de9acb74fb9c66de35b5a835d02ed67047733a7b96870ae77a2fa5235adc402f79281"
    "70cd07fc1ed38b9ab6f1d59bdb1c10f412a97057606a8f42e887030a2681801e08399f80ffd0ff00f3d132df"
    "b21ed26f84da5d841bc457594a41c400d6d933f0a631e64a9b78d6dd995fa6426dae77a7b61dc815f6c31bd2"
    "73417178042c06c9d74893fc83907d5e93ca90ae2487087eee23ede4afc07d769136713323bf3163acc0ffd1"
    "ff00ed2dc19ee43da51cd8ed4a23bc42a98ea91bbec36840c4c9aa618958d74dbc6b6e2a4d7b805eceb4dfcf"
    "055344fda92086d6f01ba031ddf3870f16a7d68972522b720824dbb2b3f09326b7923a3443de6dd81eeee449"
    "ac28b0ffd2ff00e56aea5b90f4fce1288ef00983e3e179cd97cef267922828e8c8c6de35b713bbbe73633088"
    "ad80caf574c45b12b021bbe23af36b72ca625f8b4baa5eae15f7c091e39660107a96865b3f8f3f182202f654"
    "52277d6997dfc8ffd3ff00db2f61f75a769bfc73b52953b3a55edc1ab123223a996c17fcc83fd1ecf26de35b"
    "713cb571ded5901ad5b651b543d922e7682815fdb21d7f238e30a35af117e45bd0cd02e0fa80f3401de157d5"
    "7a568a2d49e93e9d6bf32e49fcffd4ff008dc9fbad377e607f74b728a5a1412fb5bfed257752ef980b50d2b0"
    "36f1adb22baa0b9ac981b782452889c0f740b29711d7f67c6eca7ccf5abe06bef3f3526f81739f40b0faa1bb"
    "783156ee5039933a43265417743fffd9"
)


#: A 100x300 grey JPEG with 4x1 luma sampling, sequential and arithmetic-coded with a restart
#: interval per MCU, from ``cjpeg -sample 4x1,1x1,1x1`` and ``jpegtran -arithmetic -restart 1B``.
#: Each row of 8 pixel rows ends with an MCU at the picture's right edge, 4 of whose 32 columns
#: lie in the picture.
_ARITHMETIC_GREY_WITH_EDGE_INTERVALS = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb00430003020203020203030303040303040508050504"
    "04050a070706080c0a0c0c0b0a0b0b0d0e12100d0e110e0b0b1016101113141515150c0f1718161418121415"
    "14ffdb00430103040405040509050509140d0b0d141414141414141414141414141414141414141414141414"
    "1414141414141414141414141414141414141414141414141414ffc9001108012c0064030141000211010311"
    "01ffcc000a0010100501101105ffdd00040001ffda000c03010002110311003f0020ffd020ffd120ffd220ff"
    "d320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120"
    "ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd0"
    "20ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ff"
    "d720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520"
    "ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd4"
    "20ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ff"
    "d320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120"
    "ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd0"
    "20ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ff"
    "d720ffd020ffd120ffd220ffd320ffd420ffd520ffd620ffd720ffd020ffd120ffd220ffd320ffd420ffd520"
    "ffd620ffd9"
)


#: The DC scan of a 9x200 grey noise picture, progressive and arithmetic-coded with a restart
#: interval per block, from ``cjpeg -grayscale`` and ``jpegtran -arithmetic -progressive
#: -restart 1B``, with an end-of-image marker in place of its later scans.
_ARITHMETIC_PROGRESSIVE_DC_SCAN = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707070909080a0c140d0c0b"
    "0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c1c2837292c30313434341f27393d38323c2e3334"
    "32ffca000b0800c8000901011100ffcc00040010ffdd00040001ffda0008010100000001f6ffd0ceffd1fb80"
    "ffd2c0ffd3f6ffd4f6ffd5f8ffd6c0ffd7f0ffd0c0ffd1fcffd2d080ffd3ccffd4ffd5ffd6ce80ffd7f0ffd0"
    "d0ffd1ffd2c8ffd3e0ffd4d0ffd5fbffd6d0a0ffd7b0ffd0e0ffd1e0ffd2d0b0ffd3e0ffd4fcffd5e0ffd6f0"
    "ffd7c8ffd0fbffd1c8ffd2c0ffd3ffd4ffd5c0ffd6fdc0ffd7fb80ffd0f0ffd1b0ffd2d0ffd3f6ffd4d170ff"
    "d5e0ffd6ceffd7f6ffd0f6ffcc00041005ffd9"
)


def _arithmetic_dc_scan_ending_after_rows_and_restart_marker(rows: int) -> bytes:
    """The progressive DC scan with data for its first ``rows`` rows and a restart marker, then EOI.

    libjpeg smooths the blocks of its first rows with those below them, which the cut leaves out.
    """
    raw = _ARITHMETIC_PROGRESSIVE_DC_SCAN
    start = _scan_data_start(raw)
    restarts = [start + m.start() for m in re.finditer(rb"\xff[\xd0-\xd7]", raw[start:])]
    blocks_per_row = 2
    return raw[: restarts[rows // 8 * blocks_per_row - 1] + 2] + b"\xff\xd9"


def _arithmetic_grey_ending_before_an_edge_interval() -> bytes:
    """The grey picture with edge intervals, with data for its first three MCUs, then EOI.

    Its data ends with the restart marker before the MCU at the right edge of its first rows.
    """
    raw = _ARITHMETIC_GREY_WITH_EDGE_INTERVALS
    start = _scan_data_start(raw)
    restarts = [start + m.start() for m in re.finditer(rb"\xff[\xd0-\xd7]", raw[start:])]
    return raw[: restarts[2] + 2] + b"\xff\xd9"


def _arithmetic_gradient_ending_after_rows(
    rows: int, *, into_restart: int = 0
) -> Callable[[], bytes]:
    """The sequential arithmetic-coded gradient with data for its first ``rows`` rows, then EOI.

    The cut falls ``into_restart`` bytes into the restart marker after those rows: before it
    (0), after its ``FF`` (1), which libjpeg skips as a fill byte, or after it (2). libjpeg's
    arithmetic decoder decodes the rest from zero bytes, each interval from its initial
    statistics: a pattern of many colours, which repeats every interval.
    """
    mcu_height = 16
    assert rows % mcu_height == 0

    def make() -> bytes:
        raw = _ARITHMETIC_GRADIENT_WITH_RESTARTS
        start = _scan_data_start(raw)
        restarts = [start + m.start() for m in re.finditer(rb"\xff[\xd0-\xd7]", raw[start:])]
        cut = restarts[rows // mcu_height - 1] + into_restart
        return raw[:cut] + b"\xff\xd9"

    return make


def _arithmetic_gradient_without_scan_data() -> bytes:
    """The sequential arithmetic-coded gradient with restart intervals, cut where its data starts.

    Its scan codes six intervals, so its whole data holds five restart markers.
    """
    raw = _ARITHMETIC_GRADIENT_WITH_RESTARTS
    return raw[: _scan_data_start(raw)] + b"\xff\xd9"


def _arithmetic_grey_block_with_restart_interval() -> bytes:
    """The mid-grey block with a restart interval of one MCU: its scan is a single interval.

    Its whole data holds no restart marker, and still codes no byte.
    """
    raw = _ARITHMETIC_GREY_BLOCK
    scan = raw.index(b"\xff\xda")
    return raw[:scan] + b"\xff\xdd\x00\x04\x00\x01" + raw[scan:]


def _arithmetic_gradient_cut_in_its_second_conditioning_table() -> bytes:
    """The arithmetic-coded gradient cut inside the DAC segment before its second scan.

    Its decoder cannot wait for more data, so it fails at the cut before Pillow ends the file.
    """
    raw = _ARITHMETIC_GRADIENT
    return raw[: raw.index(b"\xff\xcc", raw.index(b"\xff\xda")) + 3]


def _picture_with_third_quarter_after_scan_bytes(scan_bytes: int) -> bytes:
    """A download in four parts at once that got the first ``scan_bytes`` and the third part.

    Zero bytes stand for the rest of the file, which its download tool reserved at full size.
    """
    raw = _picture_jpeg()
    cut = _scan_data_start(raw) + scan_bytes
    quarter = len(raw) // 4
    return b"".join(
        (
            raw[:cut],
            bytes(2 * quarter - cut),
            raw[2 * quarter : 3 * quarter],
            bytes(len(raw) - 3 * quarter),
        )
    )


def _picture_with_hole_after_scan_bytes(scan_bytes: int, hole: int) -> bytes:
    """The picture, optimized with restart intervals, with ``hole`` zero bytes in place of data.

    The hole, past the 1 KiB minimum, is longer than the zero bytes one restart interval codes
    but shorter than those the whole scan could, so only the interval bounds it.
    """
    raw = _picture_jpeg(optimize=True, restart_marker_rows=1)
    cut = _scan_data_start(raw) + scan_bytes
    return raw[:cut] + bytes(hole) + raw[cut + hole :]


def _without_huffman_tables(raw: bytes) -> bytes:
    """JPEG bytes without their DHT segments, which libjpeg then decodes with its standard ones."""
    while (at := raw.find(b"\xff\xc4", 0, _scan_data_start(raw))) >= 0:
        raw = raw[:at] + raw[at + 2 + int.from_bytes(raw[at + 2 : at + 4], "big") :]
    return raw


def _with_detailed_tables_first(raw: bytes) -> bytes:
    """JPEG bytes whose header first defines AC table 0 with a detailed first code, 0/1.

    The file's own tables replace it, as libjpeg reads them later.
    """
    table = bytes([0x10, 0, 1, *bytes(14), 0x01])
    return raw[:2] + b"\xff\xc4" + (2 + len(table)).to_bytes(2, "big") + table + raw[2:]


#: The gradient as a baseline arithmetic-coded JPEG, from ``jpegtran -arithmetic``.
_ARITHMETIC_BASELINE_GRADIENT = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb00430002010101010102010101020202020204030202"
    "02020504040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a"
    "0affdb004301020202020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a"
    "0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0affc900110800600040030122000211010311"
    "01ffcc000a0010100501101105ffda000c03010002110311003f00ff00f340affdd69bbf4594aa15ed9f21b0"
    "9f44cd6de9acb74fb9c66de35b5a835d02ed67047733a7b96870ae77a2fa5235adc402f7928170cd07fc1ed3"
    "8b9ab6f1d59bdb1c10f412a97057606a8f42e887030a2681801e08399f9b3100f539c17fedbb04460e421baf"
    "49db2768fc7eded88b3104331af1ab84b0f69c2ac5a9a4e0b133125511dfc69bbfc5781f5037e88596b51ff0"
    "b21b9602a36ac06c462bf713856f79cf489640767e7d1ee72ca39f1fe77f39f365ccb904241e2dbb66659486"
    "7bebd191ddcbfc5f2fc7c3326e2c905779743047db4e0c3928b6baded8a1b6418a1deb0e1954ca1a40a60ae6"
    "d9c6926fe38d0bd783e034f46e8c7977da982082d099e5068fae1b11a736319760b7870bdfeb27fec3a84e62"
    "2d3880fc8753318462d69194e4833124a5104ac01005404fb70b43c8f106d77b244c6b27e4b4c08438a8500e"
    "4ae610f07ce11bf3f4d83469138fcc434e3e7901322075ac0e7317dac119e4484eceaab6917f1d064f8ae8ea"
    "5ba5961c30eb1d4d8070748d36133653f198705b73267a975789fc058d2b2cb0b010407f2c2a50d1515c660f"
    "74ecff00171ff425ae075e9d2cde20ffd9"
)
#: Bytes Pillow hands libjpeg at a time: ``ImageFile.MAXBLOCK``, which a test keeps in step.
_PILLOW_READ_BLOCK = 64 * 1024


def _with_read_block_ending_at(raw: bytes, offset: int) -> bytes:
    """``raw`` with a comment, so the first block Pillow hands libjpeg ends before ``offset``."""
    payload = _PILLOW_READ_BLOCK - offset - 4
    return b"".join(
        (raw[:2], b"\xff\xfe", (payload + 2).to_bytes(2, "big"), bytes(payload), raw[2:])
    )


def _over_a_read_block(raw: bytes) -> bytes:
    """``raw`` with its first read block ending three quarters through its first scan's data."""
    start = _scan_data_start(raw)
    end = re.compile(rb"\xff[^\x00\xd0-\xd7]").search(raw, start)
    assert end is not None
    return _with_read_block_ending_at(raw, start + (end.start() - start) * 3 // 4)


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


def _picture_ending_after_rows_then(rows: int, segment: bytes) -> Callable[[], bytes]:
    """The picture with scan data for its first ``rows`` rows, then a whole ``segment`` and nothing.

    libjpeg stops the scan at the segment's marker and reads the segment; the file ends right
    after it, so the decode ends there with no end-of-image marker.
    """
    return lambda: _picture_ending_after_rows(rows, end_marker=False)() + segment


def _grey_cut_after_its_first_data_ff() -> bytes:
    """A mid-grey 128x96 JPEG with noisy blocks in its top row, cut after its first ``FF`` data
    byte, then an end-of-image marker.

    libjpeg reads that ``FF`` as a fill byte before the marker. The probe keeps it as the data
    byte ``FF 00`` with its zero bytes, which changes the rows; without it, the zero bytes would
    decode as the mid-grey fill.
    """
    rng = np.random.default_rng(41)
    pixels = np.full((96, 128), 128, dtype=np.uint8)
    for left in range(0, 128, 8):
        if rng.random() < 0.3:
            pixels[:8, left : left + 8] = rng.integers(0, 256, (8, 8))
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG", quality=90, optimize=True)
    raw = buf.getvalue()
    return raw[: raw.index(b"\xff\x00", _scan_data_start(raw)) + 1] + b"\xff\xd9"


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
    "32_rows_then_whole_comment": _picture_ending_after_rows_then(32, b"\xff\xfe\x00\x02"),
    # An end-of-image marker appended to these bytes would complete this comment; libjpeg waits
    # for the rest of it.
    "32_rows_then_comment_cut_short": _picture_ending_after_rows_then(32, b"\xff\xfe\x00\x04\x41"),
    "32_rows_then_restart_interval": _picture_ending_after_rows_then(
        32, b"\xff\xdd\x00\x04\x00\x01"
    ),
    # A small picture's scan data in a huge frame, decoded at half scale.
    "huge": lambda: _jpeg_declaring(_HUGE_SIZE),
    "grey_after_its_first_data_ff": _grey_cut_after_its_first_data_ff,
    "arithmetic_32_rows": _arithmetic_gradient_ending_after_rows(32),
    "arithmetic_16_rows_and_restart_marker": _arithmetic_gradient_ending_after_rows(
        16, into_restart=2
    ),
    "arithmetic_32_rows_and_fill_byte": _arithmetic_gradient_ending_after_rows(32, into_restart=1),
    # The interval after the marker reaches past row 32; the missing restart markers show it cut.
    "arithmetic_32_rows_and_restart_marker": _arithmetic_gradient_ending_after_rows(
        32, into_restart=2
    ),
    "arithmetic_no_scan_data": _arithmetic_gradient_without_scan_data,
    # The interval after the marker shows too little of a replay to change a row.
    "arithmetic_grey_before_an_edge_interval": _arithmetic_grey_ending_before_an_edge_interval,
    "arithmetic_progressive_48_rows_and_restart_marker": lambda: (
        _arithmetic_dc_scan_ending_after_rows_and_restart_marker(48)
    ),
    "arithmetic_32_rows_over_a_read_block": lambda: _over_a_read_block(
        _arithmetic_gradient_ending_after_rows(32)()
    ),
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
    # libjpeg decodes the zeros as more MCUs, then the real tail as the MCUs after them.
    "8_scan_bytes_zero_hole": _picture_ending_after_scan_bytes(8, zero_hole=True),
    "200_scan_bytes_444_zero_hole": _picture_ending_after_scan_bytes(
        200, subsampling=0, zero_hole=True
    ),
    "200_scan_bytes_optimized_tables_zero_hole": _picture_ending_after_scan_bytes(
        200, optimize=True, zero_hole=True
    ),
    "200_scan_bytes_with_restarts_zero_hole": _picture_ending_after_scan_bytes(
        200, restart_marker_rows=1, zero_hole=True
    ),
    "32_rows_zero_hole": _picture_ending_after_rows(32, zero_hole=True),
    "32_rows_optimized_tables_zero_hole": _picture_ending_after_rows(
        32, optimize=True, zero_hole=True
    ),
    "32_rows_no_restarts_zero_hole": _picture_ending_after_rows(
        32, restart_intervals=False, zero_hole=True
    ),
    "200_scan_bytes_and_third_quarter": lambda: _picture_with_third_quarter_after_scan_bytes(200),
    "8_scan_bytes_then_2_kib_hole_with_restarts": lambda: _picture_with_hole_after_scan_bytes(
        8, 2048
    ),
    "8_scan_bytes_zero_hole_standard_tables_left_out": lambda: _without_huffman_tables(
        _picture_ending_after_scan_bytes(8, zero_hole=True)()
    ),
    # The zeros decode as the DC coefficients of the progressive first scan's every MCU; libjpeg
    # skips the rest up to the tail's next marker, which ends the last scan's data.
    "progressive_8_scan_bytes_zero_hole": _picture_ending_after_scan_bytes(
        8, progressive=True, zero_hole=True
    ),
    "progressive_200_scan_bytes_444_zero_hole": _picture_ending_after_scan_bytes(
        200, progressive=True, subsampling=0, zero_hole=True
    ),
}
#: The picture whose data stops past its first band, or arithmetic-coded files whose data stops
#: there or is whole: the rows they hold are worth embedding.
ENDING_PAST_FIRST_BAND: dict[str, Callable[[], bytes]] = {
    "360_rows_444": _picture_ending_after_rows(360, subsampling=0),
    "48_rows": _picture_ending_after_rows(48),
    "48_rows_cut_off": _picture_ending_after_rows(48, end_marker=False),
    "48_rows_444_cut_off": _picture_ending_after_rows(48, subsampling=0, end_marker=False),
    "stray_comment_after_48_rows": _stray_segment_after_rows(0xFE, 48),
    "stray_huffman_table_after_48_rows": _stray_segment_after_rows(0xC4, 48),
    "48_rows_then_whole_comment": _picture_ending_after_rows_then(48, b"\xff\xfe\x00\x02"),
    "corrupt_byte_in_first_band": lambda: _corrupt_byte_in_first_band(cut_off=False),
    "corrupt_byte_in_first_band_cut_off": lambda: _corrupt_byte_in_first_band(cut_off=True),
    "360_rows_444_no_restarts_zero_padded": _picture_ending_after_rows(
        360, subsampling=0, restart_intervals=False, zero_padded=True
    ),
    "48_rows_no_restarts_zero_padded": _picture_ending_after_rows(
        48, restart_intervals=False, zero_padded=True
    ),
    "arithmetic_48_rows": _arithmetic_gradient_ending_after_rows(48),
    "arithmetic_48_rows_and_restart_marker": _arithmetic_gradient_ending_after_rows(
        48, into_restart=2
    ),
    # Read as a data byte, the fill byte would change the last MCUs of rows 32 to 47, which
    # libjpeg's arithmetic decoder finishes from the bytes after the data, and so row 32.
    "arithmetic_48_rows_and_fill_byte": _arithmetic_gradient_ending_after_rows(48, into_restart=1),
    "arithmetic_intact": lambda: _ARITHMETIC_GRADIENT_WITH_RESTARTS,
    "arithmetic_intact_without_restarts": lambda: _ARITHMETIC_BASELINE_GRADIENT,
    "arithmetic_intact_with_empty_last_interval": lambda: _ARITHMETIC_EMPTY_LAST_INTERVAL,
    "arithmetic_intact_with_edge_intervals": lambda: _ARITHMETIC_GREY_WITH_EDGE_INTERVALS,
}
#: The picture with a zero hole past its first band, and the download cut where the hole starts:
#: the real tail, which libjpeg decodes as the MCUs after the hole, is left out.
WITH_ZERO_HOLE: dict[str, tuple[Callable[[], bytes], Callable[[], bytes]]] = {
    "240_rows": (
        _picture_ending_after_rows(240, end_marker=False),
        _picture_ending_after_rows(240, zero_hole=True),
    ),
    "360_rows_444_no_restarts": (
        _picture_ending_after_rows(360, subsampling=0, restart_intervals=False, end_marker=False),
        _picture_ending_after_rows(360, subsampling=0, restart_intervals=False, zero_hole=True),
    ),
    "48_rows_optimized_tables": (
        _picture_ending_after_rows(48, optimize=True, end_marker=False),
        _picture_ending_after_rows(48, optimize=True, zero_hole=True),
    ),
    "48_rows_no_restarts": (
        _picture_ending_after_rows(48, restart_intervals=False, end_marker=False),
        _picture_ending_after_rows(48, restart_intervals=False, zero_hole=True),
    ),
    # Of the 2795 bytes of the progressive picture's first scan, which codes its DC coefficients.
    "progressive_2000_scan_bytes": (
        _picture_ending_after_scan_bytes(2000, progressive=True, end_marker=False),
        _picture_ending_after_scan_bytes(2000, progressive=True, zero_hole=True),
    ),
}
#: Intact JPEGs whose scan data holds long runs of zero bytes: optimized tables code a uniform
#: area with their first codes, all zero bits.
WITH_LONG_ZERO_RUNS: dict[str, Callable[[], bytes]] = {
    "white_optimized_tables": lambda: _optimized_jpeg(np.full((480, 640, 3), 255, np.uint8)),
    "white_grey_optimized_tables": lambda: _optimized_jpeg(np.full((480, 640), 255, np.uint8)),
    "picture_optimized_tables_444": lambda: _picture_jpeg(optimize=True, subsampling=0),
    "large_white_optimized_tables": lambda: _optimized_jpeg(
        np.full((2048, 2048, 3), 255, np.uint8)
    ),
    # One component sampled 2x2, coded a block at a time: 4800 MCUs, not 1200.
    "white_grey_sampled_2x2_optimized_tables": lambda: _with_sampling_factors(
        _optimized_jpeg(np.full((480, 640), 255, np.uint8)), 0x22
    ),
    "white_optimized_tables_after_replaced_table": lambda: _with_detailed_tables_first(
        _optimized_jpeg(np.full((480, 640, 3), 255, np.uint8))
    ),
    # Each restart interval of 1000 white MCUs codes as 1500 zero bytes.
    "large_white_optimized_tables_with_restarts": lambda: _optimized_jpeg(
        np.full((2048, 2048, 3), 255, np.uint8), restart_marker_blocks=1000
    ),
    # The same, with luma's four blocks a MCU named by the id that Cr repeats.
    "large_white_optimized_tables_with_restarts_and_repeated_id": lambda: _with_cr_named_as_luma(
        _optimized_jpeg(np.full((2048, 2048, 3), 255, np.uint8), restart_marker_blocks=1000)
    ),
    # A progressive first scan codes each block's DC coefficient alone: one zero bit when white.
    "large_white_progressive": lambda: _optimized_jpeg(
        np.full((2048, 2048, 3), 255, np.uint8), progressive=True
    ),
    "large_white_grey_progressive": lambda: _optimized_jpeg(
        np.full((2048, 2048), 255, np.uint8), progressive=True
    ),
}


def _with_cr_named_as_luma(raw: bytes) -> bytes:
    """Baseline JPEG bytes whose frame and scan headers give Cr the id of luma, 1.

    libjpeg reads the second id 1 of the scan as the frame's third component, Cr.
    """
    sof = raw.index(b"\xff\xc0")
    sos = raw.index(b"\xff\xda")
    assert raw[sof + 16] == raw[sos + 9] == 3
    cr_as_luma = b"\x01"
    return b"".join(
        (
            raw[: sof + 16],
            cr_as_luma,
            raw[sof + 17 : sos + 9],
            cr_as_luma,
            raw[sos + 10 :],
        )
    )


def _optimized_jpeg(
    pixels: np.ndarray, *, restart_marker_blocks: int = 0, progressive: bool = False
) -> bytes:
    """JPEG bytes with Huffman tables optimized for ``pixels``."""
    buf = io.BytesIO()
    Image.fromarray(pixels).save(
        buf,
        format="JPEG",
        quality=95,
        optimize=True,
        restart_marker_blocks=restart_marker_blocks,
        progressive=progressive,
    )
    return buf.getvalue()


#: The picture cut inside the tables or header before one of its later scans, as the arguments
#: ``marker``, ``scan``, ``into`` and ``subsampling`` of ``_picture_cut_in_segment_before_scan``.
CUT_BETWEEN_SCANS: dict[str, tuple[int, int, int, int]] = {
    "in_the_huffman_table_before_it": (0xC4, 1, 20, -1),
    "in_the_huffman_table_length": (0xC4, 1, 3, -1),
    "in_its_header": (0xDA, 1, 6, -1),
    "in_its_header_444": (0xDA, 1, 6, 0),
    # libjpeg's script codes no Huffman table before the scan refining the DC coefficients.
    "in_the_header_of_the_dc_refinement": (0xDA, 6, 9, -1),
    "in_the_huffman_table_before_the_last": (0xC4, 9, 30, 0),
}
#: Progressive pictures whose data stops early in a scan after their first, or in the tables and
#: header before that scan. Every scan covers all the picture's rows, so the first holds them all,
#: coarsely.
CUT_IN_A_LATER_SCAN: dict[str, Callable[[], bytes]] = {
    **{name: _picture_cut_in_segment_before_scan(*cut) for name, cut in CUT_BETWEEN_SCANS.items()},
    "arithmetic_in_its_conditioning_table": (
        _arithmetic_gradient_cut_in_its_second_conditioning_table
    ),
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
    "first_band_over_grey_without_end_marker": lambda: _fill_below_first_band()[:-2],
    "first_band_over_grey_then_comment_without_end_marker": lambda: (
        _fill_below_first_band()[:-2] + b"\xff\xfe\x00\x02"
    ),
    # Its scan codes no byte at all.
    "arithmetic_grey_block": lambda: _ARITHMETIC_GREY_BLOCK,
    "arithmetic_grey_block_with_restart_interval": _arithmetic_grey_block_with_restart_interval,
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
    # No scan precedes the cut header, so nothing of the picture arrived.
    "cut_in_its_only_scan_header": (
        _picture_cut_in_segment_before_scan(0xDA, scan=0, into=6, progressive=False),
        "Truncated File Read",
    ),
    "progressive_cut_in_its_first_scan_header": (
        _picture_cut_in_segment_before_scan(0xDA, scan=0, into=7),
        "Truncated File Read",
    ),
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


@pytest.mark.parametrize(
    ("marker", "scan", "into", "subsampling"),
    CUT_BETWEEN_SCANS.values(),
    ids=CUT_BETWEEN_SCANS.keys(),
)
def test_progressive_jpeg_cut_between_scans_keeps_the_scans_before_the_cut(
    qwen_backend: TransformersLayoutBackend, marker: int, scan: int, into: int, subsampling: int
) -> None:
    cut = _picture_cut_in_segment_before_scan(marker, scan, into, subsampling)()
    rgb = qwen_backend.decode_image_rgb(cut)
    at_the_segment = _picture_cut_in_segment_before_scan(marker, scan, 0, subsampling)()
    assert rgb.tobytes() == qwen_backend.decode_image_rgb(at_the_segment).tobytes()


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


@pytest.mark.parametrize(("cut", "file"), WITH_ZERO_HOLE.values(), ids=WITH_ZERO_HOLE)
def test_backend_decodes_jpeg_with_a_zero_hole_as_the_download_cut_there(
    qwen_backend: TransformersLayoutBackend,
    cut: Callable[[], bytes],
    file: Callable[[], bytes],
) -> None:
    decoded, errors = qwen_backend._decode_images_batch([("img", file())])
    assert errors == {}
    assert [key for key, _ in decoded] == ["img"]
    assert decoded[0][1].tobytes() == qwen_backend.decode_image_rgb(cut()).tobytes()


@pytest.mark.parametrize(
    ("dc", "ac", "block"),
    [
        # libjpeg's standard luminance tables: 63 AC coefficients of -1, each 2 + 1 bits.
        ((2, 0x00), (2, 0x01), (2 + 63 * 3, False)),
        # Its standard chrominance tables: DC unchanged, then end of block.
        ((2, 0x00), (2, 0x00), (4, True)),
        # A DC step of -1, then four runs of 16 zero coefficients.
        ((1, 0x01), (3, 0xF0), (1 + 1 + 4 * 3, True)),
        # A coefficient of -3 after 14 zeros, at 15, 30, 45 and 60.
        ((2, 0x00), (4, 0xE2), (2 + 5 * 6, False)),
    ],
    ids=["standard_luminance", "standard_chrominance", "dc_step_and_zrl", "sparse_detail"],
)
def test_blocks_decoded_from_zero_bits(
    dc: tuple[int, int], ac: tuple[int, int], block: tuple[int, bool]
) -> None:
    assert imaging._zero_coded_block(dc, ac) == block


@pytest.mark.parametrize(
    "make",
    [
        _picture_ending_after_scan_bytes(8, zero_hole=True),
        _picture_ending_after_scan_bytes(8, subsampling=0, restart_marker_rows=1, zero_hole=True),
        _picture_ending_after_scan_bytes(8, progressive=True, zero_hole=True),
    ],
    ids=["4:2:0", "4:4:4_with_restarts", "progressive"],
)
def test_zero_hole_search_reads_any_header_without_raising(make: Callable[[], bytes]) -> None:
    raw = make()
    assert imaging._zero_hole(raw) is not None
    for at in range(2, _scan_data_start(raw)):
        for value in (0x00, 0x01, 0x11, 0x44, 0xFF, raw[at] ^ 0x80):
            imaging._zero_hole(raw[:at] + bytes([value]) + raw[at + 1 :])
        imaging._zero_hole(raw[:at] + bytes(len(raw) - _REAL_TAIL - at) + raw[-_REAL_TAIL:])


def test_zero_hole_search_skips_a_scan_whose_table_is_redefined_empty() -> None:
    raw = _picture_ending_after_scan_bytes(8, zero_hole=True)()
    sos = raw.index(b"\xff\xda")
    empty = b"\xff\xc4\x00\x13\x10" + bytes(16)
    assert imaging._zero_coded_scan(raw[:sos] + empty + raw[sos:]) is None


@pytest.mark.parametrize(
    ("spectral_start", "spectral_end", "refinement"),
    [(1, 63, 0), (0, 5, 0), (0, 0, 1)],
    ids=["ac_first_scan", "dc_with_ac_coefficients", "dc_refinement"],
)
def test_zero_hole_search_reads_only_a_progressive_dc_first_scan(
    spectral_start: int, spectral_end: int, refinement: int
) -> None:
    raw = _picture_ending_after_scan_bytes(8, progressive=True, zero_hole=True)()
    assert imaging._zero_hole(raw) is not None
    # The first scan header's Ss, Se and Ah, which end it with Al.
    at = _scan_data_start(raw) - 3
    point_transform = raw[at + 2] & 15
    header_end = bytes((spectral_start, spectral_end, refinement << 4 | point_transform))
    assert imaging._zero_hole(raw[:at] + header_end + raw[at + 3 :]) is None


def test_zero_hole_search_stays_within_the_scan_data_for_any_declared_size() -> None:
    raw = _with_frame_size(_optimized_jpeg(np.full((480, 640, 3), 255, np.uint8)), (65535, 65535))
    tracemalloc.start()
    try:
        assert imaging._zero_hole(raw) is None
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024


@pytest.mark.parametrize("make", WITH_LONG_ZERO_RUNS.values(), ids=WITH_LONG_ZERO_RUNS)
def test_backend_decodes_intact_jpeg_with_long_zero_runs_whole(
    qwen_backend: TransformersLayoutBackend, make: Callable[[], bytes]
) -> None:
    raw = make()
    assert bytes(imaging._MIN_ZERO_HOLE) in raw[_scan_data_start(raw) :]
    with Image.open(io.BytesIO(raw)) as img:
        assert qwen_backend.decode_image_rgb(raw).tobytes() == img.convert("RGB").tobytes()


#: Arithmetic-coded JPEGs, which libjpeg cannot decode a block at a time.
ARITHMETIC: dict[str, bytes] = {
    "baseline": _ARITHMETIC_BASELINE_GRADIENT,
    "progressive": _ARITHMETIC_GRADIENT,
}


def test_pillow_read_block_is_the_one_the_tests_cross() -> None:
    assert ImageFile.MAXBLOCK == _PILLOW_READ_BLOCK


@pytest.mark.parametrize("raw", ARITHMETIC.values(), ids=ARITHMETIC.keys())
def test_backend_decodes_arithmetic_jpeg_whose_scan_crosses_a_read_block(
    qwen_backend: TransformersLayoutBackend, raw: bytes
) -> None:
    rgb = qwen_backend.decode_image_rgb(_over_a_read_block(raw))
    assert rgb.tobytes() == qwen_backend.decode_image_rgb(raw).tobytes()


@pytest.mark.parametrize("raw", ARITHMETIC.values(), ids=ARITHMETIC.keys())
def test_open_image_decodes_arithmetic_jpeg_whose_scan_crosses_a_read_block(raw: bytes) -> None:
    with imaging.open_image(_over_a_read_block(raw)) as img, imaging.open_image(raw) as whole:
        assert img.tobytes() == whole.tobytes()


def test_backend_refuses_arithmetic_jpeg_cut_in_its_first_band(
    qwen_backend: TransformersLayoutBackend,
) -> None:
    raw = _ARITHMETIC_BASELINE_GRADIENT
    with pytest.raises(OSError, match="broken data stream"):
        qwen_backend.decode_image_rgb(raw[: _scan_data_start(raw) + 8])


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
        "progressive_cut_between_scans.jpg": _picture_cut_in_segment_before_scan(0xC4, 1, 20)(),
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
    zero_hole = root / "32_rows_zero_hole.jpg"
    zero_hole.write_bytes(_picture_ending_after_rows(32, restart_intervals=False, zero_hole=True)())
    (root / "three_quarters.jpg").write_bytes(_picture_ending_after_rows(360, subsampling=0)())

    res = await _stub_indexer(store).index_folders([str(root)])

    assert res["indexed"] == 1
    assert store.list_file_failures() == {
        str(early): imaging.SCAN_DATA_ENDS_EARLY,
        str(cut_off): "image file is truncated (0 bytes not processed)",
        # The count of unread bytes is the same as for this cut left unpadded.
        str(zero_padded): "image file is truncated (5 bytes not processed)",
        str(zero_hole): "image file is truncated (5 bytes not processed)",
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
