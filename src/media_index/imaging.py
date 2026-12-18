"""Pillow decode policy for the user's own image files, and the helpers that open them.

Importing this module installs the policy for the whole process: Pillow reads its truncated-image
tolerance from a module global, which is replaced with a flag that each thread sets for itself.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO, NamedTuple

from PIL import Image, ImageFile, JpegImagePlugin

#: Pillow formats the helpers decode, tried in this order: those of ``store.IMAGE_EXTENSIONS``,
#: listed here because ``store`` imports this module through ``documents``; a test keeps the two
#: in step. Multi-picture JPEGs open through the JPEG plugin and report MPO. Pillow picks a
#: decoder by content, not by file name, so any other decoder (EPS runs Ghostscript) would only
#: widen what a file's bytes can reach.
DECODE_FORMATS = ("PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF", "AVIF")
#: Most pixels decoded at once: Pillow 13's default decompression-bomb error threshold, about
#: 179 MP or 716 MiB at Pillow's 4 bytes a pixel. Larger JPEGs decode at half scale.
MAX_DECODE_PIXELS = 2 * (1024 * 1024 * 1024 // 4 // 3)
#: Bytes of libjpeg's whole-image coefficient buffer (2 bytes a sample) for the largest JPEG
#: Pillow decodes anyway: four full-resolution components at ``MAX_DECODE_PIXELS``.
_MAX_COEFFICIENT_BYTES = 2 * 4 * MAX_DECODE_PIXELS
#: Formats whose decoder fills a cut picture from the top down, one MCU row at a time, with
#: blocks of zero coefficients: libjpeg's, for JPEG and the first picture of an MPO.
_TOLERATED_FORMATS = frozenset({"JPEG", "MPO"})
#: Pixel rows in the tallest JPEG MCU row (vertical sampling factor 4). After a cut, libjpeg
#: fills the rest of the picture one MCU row at a time, counting from the top, so bands of
#: this height lying wholly in that fill are identical at any MCU height and draft scale.
_FILL_PERIOD = 32
#: libjpeg's warning for scan data that stops before the last MCU, which Pillow never reports.
SCAN_DATA_ENDS_EARLY = "Corrupt JPEG data: premature end of data segment"
#: Zero bytes the probe of ``_scan_data_ends_in_first_band`` inserts after a scan's data: more
#: than the longest MCU, ten blocks of 64 coefficients under 4 bytes each.
_PROBE_ZEROS = bytes(4096)
#: Bytes every JPEG starts with: its start-of-image marker and the first byte of the next.
_JPEG_SIGNATURE = b"\xff\xd8\xff"
#: The end-of-image marker, which Pillow appends to a JPEG cut off before its own.
_EOI = b"\xff\xd9"
#: RST0 to RST7, which follow each other between a scan's restart intervals.
_RESTART_MARKERS = range(0xD0, 0xD8)
#: Lowest code libjpeg takes for a marker when it resyncs in a scan with restart intervals. It
#: discards a lower one, the corruption of a stuffed or restart byte, and resumes decoding at
#: the next restart marker.
_FIRST_RESYNC_STOP = 0xC0
#: Start-of-frame markers: every 0xCn but DHT (C4), JPG (C8) and DAC (CC).
_FRAME_MARKERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
#: Markers libjpeg reads after a scan's data besides EOI: tables (DHT, DAC, DQT), DNL, DRI, SOS,
#: COM and APP0 to APP15. Any other stops its decode with an error.
_MARKERS_AFTER_SCAN = frozenset({0xC4, 0xCC, 0xDB, 0xDC, 0xDD, 0xDA, 0xFE, *range(0xE0, 0xF0)})


class _ThreadFlag:
    """A flag read as one global whose value belongs to the calling thread."""

    def __init__(self) -> None:
        self._local = threading.local()

    def __bool__(self) -> bool:
        return bool(getattr(self._local, "value", False))

    @contextmanager
    def raised(self) -> Iterator[None]:
        self._local.value = True
        try:
            yield
        finally:
            self._local.value = False


#: Pillow's truncated-image tolerance, raised only while this thread retries a damaged file.
#: Pillow tests the flag's truth value when it decodes, so concurrent decodes stay strict.
_TOLERATE_DAMAGE = _ThreadFlag()
ImageFile.LOAD_TRUNCATED_IMAGES = _TOLERATE_DAMAGE  # type: ignore[assignment]


def image_size(raw: bytes) -> tuple[int, int]:
    """Stored dimensions of image bytes, read from the header alone."""
    with _open_allowing_large_jpeg(raw) as img:
        return img.size


def open_image(source: bytes | IO[bytes]) -> ImageFile.ImageFile:
    """Open an image in ``DECODE_FORMATS`` to decode at full scale, under Pillow's bomb checks."""
    fp = io.BytesIO(source) if isinstance(source, bytes) else source
    return Image.open(fp, formats=DECODE_FORMATS)


def open_image_for_embedding(raw: bytes) -> ImageFile.ImageFile:
    """Decode image bytes that will be downscaled, keeping what a damaged file still holds.

    A JPEG over ``MAX_DECODE_PIXELS`` decodes at half scale when that and libjpeg's buffers fit
    the limits of a full-scale decode; other images over it are refused, as Pillow refuses them.
    A JPEG whose data is cut off or corrupt decodes again with Pillow's truncated-image
    tolerance, which keeps the part that survived as image viewers show it, and is refused with
    the original error when nothing past the first band of rows of the picture survived, or when
    it has one scan whose data held no more than that band. A JPEG cut inside a marker segment
    after a scan, such as the tables or header of a progressive file's next scan, is judged on
    the bytes before that segment, which hold all libjpeg can use of it.
    A JPEG whose scan data stops early but still ends with an end-of-image marker, or with a
    segment that runs past the end of the file, decodes without an error, libjpeg only warning;
    it is refused with ``SCAN_DATA_ENDS_EARLY`` when it has one scan whose data held no more
    than the first band of rows. Damaged files in other formats are refused, as before.

    A JPEG that ends in zero bytes is judged as cut off where they start, as
    ``_without_zero_padding`` explains.
    """
    raw = _without_zero_padding(raw)
    img = _open_reduced(raw)
    try:
        img.load()
    except OSError as damage:
        tolerated = img.format in _TOLERATED_FORMATS
        img.close()
        if not tolerated:
            raise
        return _recover(raw, damage)
    if _scan_data_ends_in_first_band(raw, img):
        img.close()
        raise OSError(SCAN_DATA_ENDS_EARLY)
    return img


def _without_zero_padding(raw: bytes) -> bytes:
    """``raw`` without the zero bytes it ends with, when it is a JPEG; other formats unchanged.

    Some download tools reserve a file's full size up front, so a JPEG download that stops
    early holds its data, then zero bytes to that size. libjpeg decodes the zeros as more MCUs,
    each coded with its tables' first codes, and reports no error. Without them, the file is
    judged as the download cut off that it is. Zeros after the end-of-image marker, or after
    data that follows it, such as an MPO's further pictures, are never decoded, so dropping
    them changes nothing.

    Limit: zero bytes that belong to the file, such as a scan header's last byte or coded data,
    are dropped too, so the file is judged as cut that many bytes earlier. With optimized
    tables, a uniform area can code as hundreds of zero bytes, so a download cut within one
    that starts in the first band of rows is refused, padded or not.
    """
    # Other formats may end in zero bytes that hold data, such as a TIFF's last IFD offset.
    if not raw.startswith(_JPEG_SIGNATURE):
        return raw
    return raw.rstrip(b"\0")


def _open_allowing_large_jpeg(raw: bytes) -> ImageFile.ImageFile:
    try:
        return Image.open(io.BytesIO(raw), formats=DECODE_FORMATS)
    except Image.DecompressionBombError:
        if not raw.startswith(_JPEG_SIGNATURE):
            raise
        # Pillow refuses a JPEG by its stored size before it can be drafted to a smaller decode.
        img = JpegImagePlugin.jpeg_factory(io.BytesIO(raw))
        if _fits_at_half_scale(img):
            return img
        img.close()
        raise


def _fits_at_half_scale(img: JpegImagePlugin.JpegImageFile) -> bool:
    """Whether a JPEG decodes at half scale within the limits of a full-scale decode.

    Progressive and multi-scan JPEGs make libjpeg buffer every coefficient at the stored size,
    whatever the draft scale, so that buffer is bounded as well as the decoded pixels. A frame
    with a sampling factor outside 1 to 4, which libjpeg refuses to decode, never fits.
    """
    if any(not (1 <= f <= 4) for _, h, v, _ in img.layer for f in (h, v)):
        return False
    width, height = img.size
    h_max = max(h for _, h, _, _ in img.layer)
    v_max = max(v for _, _, v, _ in img.layer)
    samples = sum(-(-width * h // h_max) * -(-height * v // v_max) for _, h, v, _ in img.layer)
    half_scale_pixels = -(-width // 2) * -(-height // 2)
    return 2 * samples <= _MAX_COEFFICIENT_BYTES and half_scale_pixels <= MAX_DECODE_PIXELS


def _open_reduced(raw: bytes) -> ImageFile.ImageFile:
    img = _open_allowing_large_jpeg(raw)
    width, height = img.size
    if width * height > MAX_DECODE_PIXELS:
        # Only a JPEG that fits at half scale opens this large; draft decodes it at that scale.
        img.draft(None, (width // 2, height // 2))
    return img


def _recover(raw: bytes, damage: OSError) -> ImageFile.ImageFile:
    """Decode a damaged file again on this thread with Pillow's truncated-image tolerance.

    A file cut inside a marker segment after a scan is decoded without that segment's bytes, as
    ``_start_of_cut_segment`` explains. Raises ``damage`` when nothing past the first band of
    rows survived, or when the file has one scan whose data held no more than that band.
    """
    cut = _start_of_cut_segment(raw)
    if cut is not None:
        # Pillow would end the file at the cut, inside the segment; end it before. libjpeg's
        # arithmetic decoder, which cannot wait for more bytes, fails before Pillow ends it.
        raw = raw[:cut] + _EOI
    with _TOLERATE_DAMAGE.raised():
        img = _open_reduced(raw)
        img.load()
    # Pillow ends a file that ran out with ``_EOI``; the walk of the scan stops at a file's own
    # end-of-image marker or stray marker first, so the added one changes nothing there, nor
    # after a trimmed file's. The MCU libjpeg decodes from zero bits where the data stops, and
    # chroma upsampling past it, make later bands differ from the fill, which still judges
    # JPEGs with more than one scan.
    if not _survived_past_first_band(img) or _scan_data_ends_in_first_band(raw + _EOI, img):
        img.close()
        raise damage
    return img


def _survived_past_first_band(img: Image.Image) -> bool:
    """Whether a band of rows past the first differs from the last whole band, taken as fill.

    A decoder that failed before writing a row leaves Pillow's zero-filled buffer, which this
    also reads as fill. A picture shorter than three bands is never judged to have survived.
    """
    width, height = img.size
    last = height // _FILL_PERIOD * _FILL_PERIOD - _FILL_PERIOD
    fill = img.crop((0, last, width, last + _FILL_PERIOD)).tobytes()
    return any(
        img.crop((0, top, width, top + _FILL_PERIOD)).tobytes() != fill
        for top in range(last - _FILL_PERIOD, _FILL_PERIOD - 1, -_FILL_PERIOD)
    )


class _Scan(NamedTuple):
    """Where a JPEG's frame header and its scan are, and what the scan's data expects next."""

    #: Offset of the frame header's marker.
    frame: int
    #: Offset of the scan's first byte of entropy-coded data.
    data_start: int
    #: Offset of the marker that ends the scan's data.
    data_end: int
    #: Offset where the data of the scan's first restart interval ends, if it has intervals.
    first_interval_end: int | None
    #: Number of the restart marker the scan's data expects next, 0 to 7.
    next_restart: int


def _scan_data_ends_in_first_band(raw: bytes, img: ImageFile.ImageFile) -> bool:
    """Whether a decoded single-scan JPEG has scan data for its first band of rows only.

    ``raw`` holds the bytes libjpeg decoded ``img`` from, with or without an error.

    When a scan's data stops at a marker before its last MCU, libjpeg only warns: it decodes the
    MCU it is in from zero bits, and gives every later block zero coefficients, one colour that
    is mid-grey in colour and grey JPEGs. So a picture whose last row is one colour is decoded
    again from a probe: the file with its frame cut to four bands, which keeps that decode small,
    and with data inserted where its scan's data ends, then an end-of-image marker in place
    of what followed, which may be the damage that stopped the data. The inserted data is zero
    bytes, which libjpeg decodes as MCUs of its tables' first codes; in a scan with restart
    intervals, it is followed by the next restart marker and the scan's first interval, which
    libjpeg decodes as the picture's first MCUs. When the data ends with a restart marker, the
    first interval alone is inserted.

    A scan that reached its last MCU never reads the inserted data, so the probe's rows match the
    picture's. One that stopped early decodes it as further MCUs, which change the picture from
    the row where its data stopped, or the row above, which chroma upsampling blends. The data
    ends in the first band when the probe changes any of its rows or the row below it.

    Limits:
    - A JPEG with more than one scan is not judged: every scan covers all of the picture's rows,
      so data that runs out in a later scan leaves each row at a lower quality, or without some
      of its colour components. A JPEG whose first scan stops early but has later scans is
      kept too. A progressive file cut in the tables or header before its second scan reaches
      this check as its first scan alone, whose data is whole, which the probe never reads past.
    - libjpeg smooths a progressive picture's blocks that have no detail yet with their
      neighbours, so one whose first scan stops within two bands of rows, or the MCU row below
      them, is refused.
    - Without restart intervals, the probe's zero bytes decode as the fill when the last block
      the picture holds is exactly mid-grey and its tables' first codes mean "no change".
    """
    if img.format not in _TOLERATED_FORMATS:
        return False
    width, height = img.size
    if img.crop((0, height - 1, width, height)).getcolors(1) is None:
        return False
    scan = _find_only_scan(raw)
    if scan is None:
        return False
    if scan.data_start == scan.data_end:
        return True  # A scan codes each of its blocks in one bit at least.
    stored_height = int.from_bytes(raw[scan.frame + 5 : scan.frame + 7], "big")
    scale = -(-stored_height // height)
    probe_height = min(stored_height, 4 * _FILL_PERIOD * scale)
    inserted = _PROBE_ZEROS
    if scan.first_interval_end is not None:
        replay = raw[scan.data_start : scan.first_interval_end]
        if (
            scan.data_end - scan.data_start >= 2
            and raw[scan.data_end - 2] == 0xFF
            and raw[scan.data_end - 1] in _RESTART_MARKERS
        ):
            # libjpeg has read the restart marker the data ends with: the replay is the next
            # interval, which zero bytes would otherwise fill with the tables' first codes.
            inserted = replay
        else:
            inserted += bytes((0xFF, _RESTART_MARKERS[scan.next_restart])) + replay
    probe = b"".join(
        (
            raw[: scan.frame + 5],
            probe_height.to_bytes(2, "big"),
            raw[scan.frame + 7 : scan.data_end],
            inserted,
            _EOI,
        )
    )
    top = (0, 0, width, _FILL_PERIOD + 1)
    try:
        with Image.open(io.BytesIO(probe), formats=("JPEG",)) as probe_img:
            if scale > 1:
                probe_img.draft(None, (probe_img.width // scale, probe_img.height // scale))
            return probe_img.crop(top).tobytes() != img.crop(top).tobytes()
    except OSError:
        # The probe is not the user's file, which decoded: its failure says nothing of the data.
        return False


def _find_only_scan(raw: bytes) -> _Scan | None:
    """Locate a JPEG's first frame header and its scan, when it has a single one.

    Reads the markers as ``_markers`` walks them. None when no frame header and scan come before
    a marker that ends libjpeg's decode, or when a second scan does.
    """
    frame: int | None = None
    scan: _Scan | None = None
    for marker in _markers(raw):
        if marker.ends_decode:
            return scan
        if marker.code in _FRAME_MARKERS and frame is None:
            frame = marker.start
        if marker.code == 0xDA and marker.data is not None:
            if scan is not None:
                return None
            if frame is not None:
                data = marker.data
                scan = _Scan(
                    frame, marker.end, data.end, data.first_interval_end, data.next_restart
                )
    return None


def _start_of_cut_segment(raw: bytes) -> int | None:
    """Offset of the marker segment a JPEG's bytes stop inside after a scan, if they do.

    libjpeg starts reading a segment over when its bytes run out, so it uses nothing of one
    that was cut: the bytes before it hold what the whole file holds. A progressive file cut in the
    tables or header before one of its later scans holds every row at the quality of its earlier
    scans, but libjpeg, waiting for the rest of the segment, outputs no row of it. So does a
    file whose scan data holds a stray marker read as a segment that runs past the end.
    """
    for marker in _markers(raw):
        if marker.cut and marker.ends_decode:
            return marker.start
    return None


class _ScanData(NamedTuple):
    """Where a scan's entropy-coded data ends, and what it expects next."""

    #: Offset of the marker that ends the data.
    end: int
    #: Offset where the data of the scan's first restart interval ends, if it has intervals.
    first_interval_end: int | None
    #: Number of the restart marker the data expects next, 0 to 7.
    next_restart: int


class _Marker(NamedTuple):
    """A marker in a JPEG as libjpeg reads it, with its segment and, for a scan, its data."""

    #: The marker's code, the byte after its ``FF``.
    code: int
    #: Offset of the marker's ``FF``.
    start: int
    #: Offset past the marker's segment, or past the marker when it ends libjpeg's decode
    #: without one. It lies past the end of the bytes when they stop inside the segment.
    end: int
    #: Whether the bytes stop inside the marker's segment.
    cut: bool = False
    #: Whether libjpeg's decode ends at this marker.
    ends_decode: bool = False
    #: For a scan, its entropy-coded data, when a marker ends it.
    data: _ScanData | None = None


def _markers(raw: bytes) -> Iterator[_Marker]:
    """The markers of a JPEG from its start-of-image on, as libjpeg reads them.

    Skips segments by their length and each scan's entropy-coded data as ``_scan_data_extent``
    delimits it. The walk ends where libjpeg's decode does, with a marker that ``ends_decode``:
    the first end-of-image marker, a marker after a scan's data that cannot follow a scan, such
    as a stray one inside the data, or one after a scan whose segment the bytes stop inside.
    Data past it, such as an MPO's further pictures, is never read. The walk ends too after a
    segment the bytes stop inside before any scan, or a scan whose data no marker ends.
    """
    scanned = False
    restart_interval = 0
    pos = 2
    while (pos := raw.find(b"\xff", pos)) >= 0 and pos + 1 < len(raw):
        code = raw[pos + 1]
        if code == 0xFF:
            pos += 1
            continue
        if code in _RESTART_MARKERS or code in (0x00, 0x01):
            pos += 2
            continue
        if code == 0xD9 or (scanned and code not in _MARKERS_AFTER_SCAN):
            yield _Marker(code, pos, pos + 2, ends_decode=True)
            return
        end = pos + 2 + int.from_bytes(raw[pos + 2 : pos + 4], "big")
        if pos + 4 > len(raw) or end > len(raw):
            # libjpeg waits for the rest of the segment, which ends its decode after a scan.
            yield _Marker(code, pos, max(end, pos + 4), cut=True, ends_decode=scanned)
            return
        if code == 0xDD:
            restart_interval = int.from_bytes(raw[pos + 4 : pos + 6], "big")
        if code != 0xDA:
            yield _Marker(code, pos, end)
            pos = end
            continue
        data = _scan_data_extent(raw, end, resyncs=restart_interval > 0)
        yield _Marker(code, pos, end, data=data)
        if data is None:
            return
        scanned = True
        pos = data.end


def _scan_data_extent(raw: bytes, start: int, *, resyncs: bool) -> _ScanData | None:
    """Where a scan's entropy-coded data starting at ``start`` ends, and its restart markers.

    The data ends at the first marker that is neither a stuffed ``FF 00`` byte nor a restart
    marker. When the scan ``resyncs``, having restart intervals, its first interval ends at its
    first restart marker, or the end of the data, and a marker below ``_FIRST_RESYNC_STOP`` is
    read as data too, as libjpeg resumes after it. None when no marker ends the data.
    """
    first_restart: int | None = None
    next_restart = 0
    pos = start
    while (pos := raw.find(b"\xff", pos)) >= 0 and pos + 1 < len(raw):
        marker = raw[pos + 1]
        if marker == 0xFF:  # A fill byte, which may come before any marker.
            pos += 1
            continue
        if marker in _RESTART_MARKERS:
            if first_restart is None:
                first_restart = pos
            next_restart = (marker - _RESTART_MARKERS[0] + 1) % len(_RESTART_MARKERS)
        elif marker != 0x00 and not (resyncs and marker < _FIRST_RESYNC_STOP):
            first_interval_end = pos if first_restart is None else first_restart
            return _ScanData(pos, first_interval_end if resyncs else None, next_restart)
        pos += 2
    return None
