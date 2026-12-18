"""Pillow decode policy for the user's own image files, and the helpers that open them.

Importing this module installs the policy for the whole process: Pillow reads its truncated-image
tolerance from a module global, which is replaced with a flag that each thread sets for itself.
"""

from __future__ import annotations

import io
import math
import threading
from collections.abc import Iterator, Mapping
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
#: Frame marker of a progressive Huffman-coded JPEG.
_PROGRESSIVE_HUFFMAN_FRAME = 0xC2
#: Frame markers of the Huffman-coded JPEGs whose zero holes ``_zero_hole`` finds: sequential
#: ones, and progressive ones whose first scan codes DC coefficients alone, as encoders' default
#: scan scripts make it.
_ZERO_HOLE_FRAMES = frozenset({0xC0, 0xC1, _PROGRESSIVE_HUFFMAN_FRAME})
#: Most components a scan codes, and of a frame's components the most a scan can name.
_MAX_COMPONENTS_IN_SCAN = 4
#: Start-of-frame markers of arithmetic-coded JPEGs: SOF9 to SOF15, but DAC (CC).
_ARITHMETIC_FRAME_MARKERS = frozenset(range(0xC9, 0xD0)) - {0xCC}
#: Fewest zero bytes in a row read as a hole in scan data: holes left by downloads span whole
#: parts of a file, and shorter runs are left to the decode.
_MIN_ZERO_HOLE = 1024
#: Bits a zero run in coded data may hold besides MCUs decoded from zero bits: the end of the
#: code it starts in, the start of the code it ends in, and the byte a stuffed ``FF 00`` adds.
_ZERO_RUN_SLACK_BITS = 64
#: How much longer than coded data can hold a zero run must be to be read as a hole.
_ZERO_RUN_MARGIN = 1.25
#: The AC code of a block in a progressive DC scan: an end of block of no bits, as such a scan
#: codes no AC coefficients, whatever AC table its header names.
_DC_SCAN_AC_CODE = (0, 0x00)
#: First codes, as ``_first_codes`` gives them, of the standard tables libjpeg decodes with
#: when a file defines none, as Motion-JPEG frames do: DC and AC, luminance and chrominance.
_STANDARD_FIRST_CODES: dict[int, tuple[int, int] | None] = {
    0x00: (2, 0x00),
    0x01: (2, 0x00),
    0x10: (2, 0x01),
    0x11: (2, 0x00),
}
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
    """Open an image in ``DECODE_FORMATS`` to decode at full scale, under Pillow's bomb checks.

    A JPEG read from a file object reaches libjpeg 64 KiB at a time, which fails an
    arithmetic-coded one whose scan data crosses a block, as ``_fed_whole`` explains; one given
    as bytes reaches it whole.
    """
    if isinstance(source, bytes):
        return _fed_whole(Image.open(io.BytesIO(source), formats=DECODE_FORMATS), source)
    return Image.open(source, formats=DECODE_FORMATS)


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
    A JPEG whose scan data stops early at a marker, after which libjpeg's decode ends at an
    end-of-image marker, at a segment that runs past the end of the file, or where the file
    ends, decodes without an error, libjpeg only warning; it is refused with
    ``SCAN_DATA_ENDS_EARLY`` when it has one scan whose data held no more than the first band
    of rows. Damaged files in other formats are refused, as before.

    A JPEG that ends in zero bytes, or whose scan data holds a hole of them, is judged as cut
    off where they start, as ``_before_zero_fill`` explains.

    Limits of arithmetic-coded JPEGs, whose decoder cannot wait for more bytes and reads a
    marker in a scan's data as zero bits to the scan's end: one cut inside its scan data fails at
    the cut, so a progressive one, which outputs no row until all its scans are read, is refused.
    One whose data stops at a marker, such as an end-of-image marker after a cut, keeps what
    those zero bits decode to.
    """
    raw = _before_zero_fill(raw)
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


def _before_zero_fill(raw: bytes) -> bytes:
    """A JPEG's bytes up to the zero bytes it ends with, or a zero hole; other formats unchanged.

    Some download tools reserve a file's full size up front, so a JPEG download that stops
    early holds its data, then zero bytes to that size. libjpeg decodes the zeros as more MCUs,
    each coded with its tables' first codes, and reports no error. Without them, the file is
    judged as the download cut off that it is. Zeros after the end-of-image marker, or after
    data that follows it, such as an MPO's further pictures, are never decoded, so dropping
    them changes nothing. A tool that fetches several parts at once can also leave zeros
    between the parts it got, such as the start of the file and its end: libjpeg decodes the
    end as the MCUs after the zeros. The file is cut where such a ``_zero_hole`` starts, so it
    is judged as that cut download, and the end, decoded in the wrong place, is left out.

    Limit: zero bytes that belong to the file, such as a scan header's last byte or coded data,
    are dropped too, so the file is judged as cut that many bytes earlier. With optimized
    tables, a uniform area can code as hundreds of zero bytes, so a download cut within one
    that starts in the first band of rows is refused, padded or not.
    """
    # Other formats may end in zero bytes that hold data, such as a TIFF's last IFD offset.
    if not raw.startswith(_JPEG_SIGNATURE):
        return raw
    raw = raw.rstrip(b"\0")
    hole = _zero_hole(raw)
    return raw if hole is None else raw[:hole]


def _zero_hole(raw: bytes) -> int | None:
    """Where the data of a JPEG's first scan holds more zero bytes in a row than it can code.

    Every code made of zero bits is its table's first, so zero bytes in scan data decode as one
    MCU over and over, which ``_zero_coded_mcu`` measures. Optimized tables usually make that
    MCU uniform, so a uniform area codes as zero bytes, at most every MCU of the scan, or of one
    restart interval, as restart markers are not zero. Other tables give it detail, such as
    libjpeg's standard tables, which make all 63 AC coefficients of its luminance blocks -1.
    A run longer than those MCUs, by ``_ZERO_RUN_MARGIN``, and than ``_MIN_ZERO_HOLE``, is a
    hole. Only a sequential Huffman-coded JPEG is read, or a progressive one whose first scan
    codes DC coefficients alone, whose MCUs are always uniform. None when it has no hole, or
    its header is inconsistent.

    Limits:
    - That coded data holds less than one detailed MCU of zero bytes in a row is measured, not
      proven. Of 7,395 JPEGs from photos, textures and banners, those with detailed MCUs held
      10 zero bytes in a row at most. A texture made for it breaks it: a faint 8x8 tile, saved
      at quality 100 so that every block quantizes to that detail, codes as zero bytes alone,
      and is refused as cut where its scan data starts.
    - A hole is missed when it is shorter than the zero bytes coded data could hold: with
      uniform MCUs, that grows with the picture, to megabytes in the largest.
    - Zero bytes of the file's own read as a hole would cut it there: one whose hole starts past
      its first band of rows is embedded as the rows before it, without an error. In a
      progressive file, those rows have only the first scan's DC coefficients, and zero bytes
      between that scan and the next one's header leave the picture at that quality.
    - A hole is not looked for in a progressive or multi-scan file's later scans, in a
      progressive file whose first scan codes AC coefficients, or in an arithmetic-coded file.
      In a progressive file's later scans, the earlier ones hold every row, so the file is
      embedded either way; the zero bytes and the tail after them only change its pixels.
    """
    # Most files hold no run this long anywhere; the walk of their markers is skipped.
    if raw.find(bytes(_MIN_ZERO_HOLE)) < 0:
        return None
    scan = _zero_coded_scan(raw)
    if scan is None:
        return None
    # A run may also end the MCU it starts in and start the one it ends in.
    coded_bits = (scan.mcu.most + 2) * scan.mcu.bits + _ZERO_RUN_SLACK_BITS
    shortest = max(_MIN_ZERO_HOLE, math.floor(_ZERO_RUN_MARGIN * coded_bits / 8) + 1)
    if shortest > scan.data_end - scan.data_start:
        return None  # A header may declare a size whose run no file could hold.
    hole = raw.find(bytes(shortest), scan.data_start, scan.data_end)
    return None if hole < 0 else hole


class _ZeroCodedMcu(NamedTuple):
    """The MCU a scan's data decodes from zero bits, and how often coded data repeats it."""

    #: Bits it takes.
    bits: int
    #: The most of it in a row in coded data: every MCU of the scan, or of one restart
    #: interval, when it is uniform, or 1 when it has detail.
    most: int


class _ZeroCodedBlock(NamedTuple):
    """A block decoded from zero bits."""

    #: Bits it takes.
    bits: int
    #: Whether all its AC coefficients are zero.
    uniform: bool


class _ZeroCodedScan(NamedTuple):
    """A Huffman-coded first scan's data, and how it decodes zero bits."""

    #: Offset of the scan's first byte of entropy-coded data.
    data_start: int
    #: Offset of the marker that ends the scan's data, or of the end of the file.
    data_end: int
    mcu: _ZeroCodedMcu


def _zero_coded_scan(raw: bytes) -> _ZeroCodedScan | None:
    """A Huffman-coded JPEG's first scan, read with the tables in effect at it.

    Reads the markers as ``_markers`` walks them. None when the frame is of another kind, or no
    scan, or no frame or table it uses, comes before the walk ends. libjpeg's standard tables
    stand for those a file does not define, as libjpeg decodes a sequential file; it refuses a
    progressive file without them either way.
    """
    first_codes = dict(_STANDARD_FIRST_CODES)
    restart_interval = 0
    frame: bytes | None = None
    for marker in _markers(raw):
        if marker.ends_decode or marker.cut:
            return None
        if marker.code in _FRAME_MARKERS and frame is None:
            if marker.code not in _ZERO_HOLE_FRAMES:
                return None
            frame = raw[marker.start : marker.end]
        elif marker.code == 0xC4:
            first_codes.update(_first_codes(raw[marker.start + 4 : marker.end]))
        elif marker.code == 0xDD:
            restart_interval = int.from_bytes(raw[marker.start + 4 : marker.start + 6], "big")
        elif marker.code == 0xDA:
            if frame is None:
                return None
            scan = raw[marker.start : marker.end]
            mcu = _zero_coded_mcu(frame, scan, first_codes, restart_interval)
            if mcu is None:
                return None
            data_end = len(raw) if marker.data is None else marker.data.end
            return _ZeroCodedScan(marker.end, data_end, mcu)
    return None


def _zero_coded_mcu(
    frame: bytes,
    scan: bytes,
    first_codes: Mapping[int, tuple[int, int] | None],
    restart_interval: int,
) -> _ZeroCodedMcu | None:
    """The MCU a scan's data decodes from zero bits.

    ``frame`` and ``scan`` are the frame and scan headers' segments, from their markers, and
    ``first_codes`` holds the ``_first_codes`` of the tables in effect. In a progressive frame,
    only a DC first scan is read. None when ``_scan_layout`` reads no layout from the headers, a
    table the scan uses is missing, or a progressive scan codes other coefficients or refines
    earlier ones.
    """
    layout = _scan_layout(frame, scan)
    if layout is None:
        return None
    progressive = frame[1] == _PROGRESSIVE_HUFFMAN_FRAME
    spectral_start, spectral_end, successive_approximation = scan[5 + 2 * scan[4] : 8 + 2 * scan[4]]
    if progressive and (spectral_start, spectral_end, successive_approximation >> 4) != (0, 0, 0):
        return None
    selectors = scan[6 : 5 + 2 * scan[4] : 2]
    bits = 0
    uniform = True
    for component, selector in zip(layout.components, selectors, strict=True):
        dc = first_codes.get(selector >> 4)
        ac = _DC_SCAN_AC_CODE if progressive else first_codes.get(0x10 | selector & 15)
        block = None if dc is None or ac is None else _zero_coded_block(dc, ac)
        if block is None:
            return None
        h, v = layout.sampling[component]
        bits += block.bits * (h * v if len(layout.components) > 1 else 1)
        uniform = uniform and block.uniform
    if not uniform:
        return _ZeroCodedMcu(bits, 1)
    mcus = layout.mcus
    return _ZeroCodedMcu(bits, min(mcus, restart_interval) if restart_interval else mcus)


class _ScanLayout(NamedTuple):
    """The frame components a scan codes, and how many MCUs it codes them in."""

    #: Each frame component's horizontal and vertical sampling factors, by position.
    sampling: list[tuple[int, int]]
    #: The frame components the scan codes, by position, as ``_scan_components`` matches them.
    components: list[int]
    #: MCUs the scan codes.
    mcus: int


def _scan_layout(frame: bytes, scan: bytes) -> _ScanLayout | None:
    """Which components a scan codes, and in how many MCUs, as libjpeg reads its headers.

    ``frame`` and ``scan`` are the frame and scan headers' segments, from their markers. None
    when a header is shorter than its counts say, when the frame declares sampling factors
    libjpeg refuses or no size, as when a DNL marker gives its height, or when
    ``_scan_components`` matches none.
    """
    if len(frame) < 10 or len(frame) < 10 + 3 * frame[9]:
        return None
    if len(scan) < 5 or len(scan) < 8 + 2 * scan[4]:
        return None
    height = int.from_bytes(frame[5:7], "big")
    width = int.from_bytes(frame[7:9], "big")
    sampling = [(byte >> 4, byte & 15) for byte in frame[11 : 10 + 3 * frame[9] : 3]]
    if not height or not width or not sampling:
        return None
    if any(not 1 <= f <= 4 for factors in sampling for f in factors):
        return None
    components = _scan_components(frame[10 : 10 + 3 * frame[9] : 3], scan[5 : 5 + 2 * scan[4] : 2])
    if not components:
        return None
    h_max = max(h for h, _ in sampling)
    v_max = max(v for _, v in sampling)
    if len(components) > 1:
        mcus = -(-width // (8 * h_max)) * -(-height // (8 * v_max))
    else:
        # A scan of one component codes it a block at a time, at its own sampled size.
        h, v = sampling[components[0]]
        mcus = -(-width * h // (8 * h_max)) * -(-height * v // (8 * v_max))
    return _ScanLayout(sampling, components, mcus)


def _scan_components(frame_ids: bytes, scan_ids: bytes) -> list[int] | None:
    """The frame components, by position, that a scan header's component ids name.

    As libjpeg matches them: the first of the frame's first four components with the id, at or
    after the position of the id in the scan, so a repeated id names a later component, as in
    files whose components all share one id. None when an id names no component or one that the
    scan already named, which libjpeg refuses.
    """
    components: list[int] = []
    for position, component_id in enumerate(scan_ids):
        searched = range(position, min(len(frame_ids), _MAX_COMPONENTS_IN_SCAN))
        component = next((at for at in searched if frame_ids[at] == component_id), None)
        if component is None or component in components:
            return None
        components.append(component)
    return components


def _first_codes(tables: bytes) -> dict[int, tuple[int, int] | None]:
    """The first code of each Huffman table a DHT segment's ``tables`` define, by class and id.

    Keys are the table's class and id byte, values the code's length and symbol: the code made
    of zero bits, which canonical Huffman codes give the first symbol of the shortest length.
    None for a table without codes, or whose first symbol the segment lacks.
    """
    codes: dict[int, tuple[int, int] | None] = {}
    pos = 0
    while pos + 17 <= len(tables):
        counts = tables[pos + 1 : pos + 17]
        length = next((n for n, count in enumerate(counts, 1) if count), None)
        has_symbol = pos + 17 < len(tables)
        codes[tables[pos]] = (length, tables[pos + 17]) if length and has_symbol else None
        pos += 17 + sum(counts)
    return codes


def _zero_coded_block(dc: tuple[int, int], ac: tuple[int, int]) -> _ZeroCodedBlock | None:
    """A block decoded from zero bits with these first codes, each a length and a symbol.

    As libjpeg decodes sequential data: the DC code and its category's bits, then AC codes until
    the block's 63 coefficients are passed. A symbol with no size ends the block, but a run of
    15 (ZRL) passes 16 coefficients; any other codes a coefficient of -(2**size - 1) after
    a run of zeros. A progressive DC scan's block is read with ``_DC_SCAN_AC_CODE``, an end of
    block of no bits. None for a DC category past 15, which libjpeg refuses.
    """
    (dc_length, category), (ac_length, symbol) = dc, ac
    run, size = divmod(symbol, 16)
    if category > 15:
        return None
    bits = dc_length + category
    if size == 0:
        return _ZeroCodedBlock(bits + ac_length * (4 if run == 15 else 1), True)
    return _ZeroCodedBlock(bits + -(-63 // (run + 1)) * (ac_length + size), False)


def _open_allowing_large_jpeg(raw: bytes) -> ImageFile.ImageFile:
    try:
        img = Image.open(io.BytesIO(raw), formats=DECODE_FORMATS)
    except Image.DecompressionBombError:
        if not raw.startswith(_JPEG_SIGNATURE):
            raise
        # Pillow refuses a JPEG by its stored size before it can be drafted to a smaller decode.
        img = JpegImagePlugin.jpeg_factory(io.BytesIO(raw))
        if not _fits_at_half_scale(img):
            img.close()
            raise
    return _fed_whole(img, raw)


def _fed_whole(img: ImageFile.ImageFile, raw: bytes) -> ImageFile.ImageFile:
    """``img``, opened from ``raw``, set to hand a JPEG's decoder all of ``raw`` at once.

    Pillow hands libjpeg a file 64 KiB at a time, and libjpeg's arithmetic decoder, unlike its
    Huffman one, cannot wait for the next block: an arithmetic-coded JPEG whose scan data
    crosses a block's end fails there, intact or not.
    """
    if isinstance(img, JpegImagePlugin.JpegImageFile):
        img.decodermaxblock = len(raw)
    return img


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
    #: Whether the scan has restart intervals and its data holds fewer restart markers than
    #: whole data does: one after each interval but the last.
    restarts_missing: bool


def _scan_data_ends_in_first_band(raw: bytes, img: ImageFile.ImageFile) -> bool:
    """Whether a decoded single-scan JPEG has scan data for its first band of rows only.

    ``raw`` holds the bytes libjpeg decoded ``img`` from, with or without an error.

    When a scan's data stops at a marker before its last MCU, libjpeg only warns: it decodes the
    MCU it is in from zero bits, and gives every later block zero coefficients, one colour that
    is mid-grey in colour and grey JPEGs. Its arithmetic decoder instead decodes the rest of the
    scan from zero bytes: a pattern of many colours, which each restart interval repeats. So a
    picture whose last row is one colour, or that is arithmetic-coded, is decoded again from a
    probe: the file with its frame cut to four bands, which keeps that decode small, and with
    data inserted where its scan's data ends, before any fill bytes if arithmetic-coded, then an
    end-of-image marker in place of what followed, which may be the damage that stopped the
    data. The inserted data is zero bytes, which libjpeg decodes as MCUs of its Huffman tables'
    first codes, or as its arithmetic decoder's own zero bytes; in a scan with restart
    intervals, it is followed by the next restart marker and the scan's first interval, which
    libjpeg decodes as the picture's first MCUs. When data ends with a restart marker, the first
    interval alone is inserted. Arithmetic-coded data is probed as data that stops in the
    interval the marker starts, as its last interval may code no byte; when it lacks a restart
    marker that whole data holds, it is also probed with the first interval alone, and either
    probe can refuse it.

    A scan that reached its last MCU decodes no MCU from the inserted data, so the probe's rows
    match the picture's: an arithmetic-coded one may read its zero bytes, which its decoder
    supplies anyway. One that stopped early decodes the inserted data as further MCUs, which
    change the picture from the row where its data stopped, or the row above, which chroma
    upsampling blends. The data ends in the first band when the probe changes any of its rows or
    the row below it.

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
    - An arithmetic-coded scan whose data stops in an interval is refused only when the probe's
      replay of its first restart interval changes rows: its zero bytes decode as the decoder's
      own, and fill the interval the data stops in. So one without restart intervals, or whose
      data stops in an interval that reaches past the row below the first band, or whose first
      interval codes no byte, is kept. Its bytes cannot tell such a cut from whole data:
      libjpeg's encoder leaves out the zero bytes that end a scan's data, which its decoder
      supplies, so whole data can end early too, before MCUs that code as zero bits.
    - Arithmetic-coded data that ends at a restart marker, or is empty, is told apart by its
      restart markers: an encoder writes one after each interval but the last, even one that
      codes no byte. With fewer, a second probe inserts the first interval right after the
      marker, and empty data is refused. With all of them, the interval after the marker is the
      last, and may code no byte, so the probe fills it from zero bytes first: data cut just
      before it is kept, and so is empty data of a scan without restart intervals or with one
      interval. A corrupted restart marker counts as missing, so whole data whose last interval
      codes no byte and starts in the first band is refused. So is data cut before an interval
      that codes no byte and starts in the first band, even when it reaches past it.
    """
    if img.format not in _TOLERATED_FORMATS:
        return False
    width, height = img.size
    arithmetic = _arithmetic_coded(raw)
    if img.crop((0, height - 1, width, height)).getcolors(1) is None and not arithmetic:
        return False
    scan = _find_only_scan(raw)
    if scan is None:
        return False
    data_end = scan.data_end
    if arithmetic:
        # libjpeg skips fill bytes before the marker that ends the data. Followed by inserted
        # data, the first would be a data byte, which changes the MCUs that its arithmetic
        # decoder finishes from the bytes after the data, the zero bytes its encoder left out.
        data_end = len(raw[:data_end].rstrip(b"\xff"))
    # Data that ends at a restart marker, or is empty, was cut, unless it is arithmetic-coded and
    # holds every restart marker of whole data: its last interval may then code no byte.
    cut_at_marker = not arithmetic or scan.restarts_missing
    if data_end <= scan.data_start:
        # A Huffman-coded scan codes each of its blocks in one bit at least. Without its final
        # zero bytes, an arithmetic-coded one can code none, as for one mid-grey block, but its
        # data still holds a restart marker after each interval but the last.
        return cut_at_marker
    insertions = [_PROBE_ZEROS]
    if scan.first_interval_end is not None:
        replay = raw[scan.data_start : scan.first_interval_end]
        next_restart = bytes((0xFF, _RESTART_MARKERS[scan.next_restart]))
        insertions = [_PROBE_ZEROS + next_restart + replay]
        if (
            cut_at_marker
            and data_end - scan.data_start >= 2
            and raw[data_end - 2] == 0xFF
            and raw[data_end - 1] in _RESTART_MARKERS
        ):
            # libjpeg has read the restart marker the data ends with: the replay is the next
            # interval, which zero bytes would otherwise fill with the tables' first codes.
            # Arithmetic-coded data keeps its probe of zero bytes first: the replay may show in
            # too little of the picture to change a row, as when the interval after the marker
            # is one MCU at its right edge, mostly past it, and a progressive picture's smoothing
            # blends what each replay changes.
            insertions = [replay, *insertions] if arithmetic else [replay]
    return any(_probe_changes_first_band(raw, img, scan, data_end, data) for data in insertions)


def _probe_changes_first_band(
    raw: bytes, img: ImageFile.ImageFile, scan: _Scan, data_end: int, inserted: bytes
) -> bool:
    """Whether a probe of ``_scan_data_ends_in_first_band`` changes the picture's first band.

    The probe is ``raw`` with its frame cut to four bands, ``inserted`` where its scan's data
    ends at ``data_end``, then an end-of-image marker; ``img`` is the picture decoded from
    ``raw``. Its first band and the row below are compared.
    """
    width, height = img.size
    stored_height = int.from_bytes(raw[scan.frame + 5 : scan.frame + 7], "big")
    scale = -(-stored_height // height)
    probe_height = min(stored_height, 4 * _FILL_PERIOD * scale)
    probe = b"".join(
        (
            raw[: scan.frame + 5],
            probe_height.to_bytes(2, "big"),
            raw[scan.frame + 7 : data_end],
            inserted,
            _EOI,
        )
    )
    top = (0, 0, width, _FILL_PERIOD + 1)
    try:
        with _fed_whole(Image.open(io.BytesIO(probe), formats=("JPEG",)), probe) as probe_img:
            if scale > 1:
                probe_img.draft(None, (probe_img.width // scale, probe_img.height // scale))
            return probe_img.crop(top).tobytes() != img.crop(top).tobytes()
    except OSError:
        # The probe is not the user's file, which decoded: its failure says nothing of the data.
        return False


def _arithmetic_coded(raw: bytes) -> bool:
    """Whether a JPEG's frame header, read as ``_markers`` walks to it, is arithmetic-coded."""
    for marker in _markers(raw):
        if marker.ends_decode:
            return False
        if marker.code in _FRAME_MARKERS:
            return marker.code in _ARITHMETIC_FRAME_MARKERS
    return False


def _find_only_scan(raw: bytes) -> _Scan | None:
    """Locate a JPEG's first frame header and its scan, when it has a single one.

    Reads the markers as ``_markers`` walks them. None when no frame header and scan come before
    a marker that ends libjpeg's decode, or when a second scan does. ``restarts_missing`` is
    False when ``_scan_layout`` reads no layout from the headers.
    """
    frame: _Marker | None = None
    scan: _Scan | None = None
    for marker in _markers(raw):
        if marker.ends_decode:
            return scan
        if marker.code in _FRAME_MARKERS and frame is None:
            frame = marker
        if marker.code == 0xDA and marker.data is not None:
            if scan is not None:
                return None
            if frame is not None:
                data = marker.data
                layout = _scan_layout(raw[frame.start : frame.end], raw[marker.start : marker.end])
                restarts_missing = (
                    data.restart_interval > 0
                    and layout is not None
                    and data.restarts < -(-layout.mcus // data.restart_interval) - 1
                )
                scan = _Scan(
                    frame.start,
                    marker.end,
                    data.end,
                    data.first_interval_end,
                    data.next_restart,
                    restarts_missing,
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
    """Where a scan's entropy-coded data ends, what it expects next, and its restart markers."""

    #: Offset of the marker that ends the data.
    end: int
    #: Offset where the data of the scan's first restart interval ends, if it has intervals.
    first_interval_end: int | None
    #: Number of the restart marker the data expects next, 0 to 7.
    next_restart: int
    #: MCUs in each of the scan's restart intervals, from the DRI segment in effect, or 0.
    restart_interval: int
    #: Restart markers the data holds.
    restarts: int


class _Marker(NamedTuple):
    """A marker in a JPEG as libjpeg reads it, with its segment and, for a scan, its data.

    The end-of-image marker that ends a walk whose bytes run out after a scan is not in them:
    its ``start`` and ``end`` are both the end of the bytes.
    """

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
    Data past it, such as an MPO's further pictures, is never read. When the bytes run out
    after a scan's data and whole segments, the walk ends with an end-of-image marker at their
    end: libjpeg has decoded all it can of the scan, and waits for more bytes, or reads the
    end-of-image marker Pillow appends to a file that ran out. The walk ends too after a segment
    the bytes stop inside before any scan, or a scan whose data no marker ends.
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
        data = _scan_data_extent(raw, end, restart_interval=restart_interval)
        yield _Marker(code, pos, end, data=data)
        if data is None:
            return
        scanned = True
        pos = data.end
    if scanned:
        yield _Marker(_EOI[1], len(raw), len(raw), ends_decode=True)


def _scan_data_extent(raw: bytes, start: int, *, restart_interval: int) -> _ScanData | None:
    """Where a scan's entropy-coded data starting at ``start`` ends, and its restart markers.

    The data ends at the first marker that is neither a stuffed ``FF 00`` byte nor a restart
    marker. When the scan has restart intervals, a ``restart_interval`` of MCUs each, its first
    interval ends at its first restart marker, or the end of the data, and a marker below
    ``_FIRST_RESYNC_STOP`` is read as data too, as libjpeg resumes after it. None when no marker
    ends the data.
    """
    resyncs = restart_interval > 0
    first_restart: int | None = None
    next_restart = 0
    restarts = 0
    pos = start
    while (pos := raw.find(b"\xff", pos)) >= 0 and pos + 1 < len(raw):
        marker = raw[pos + 1]
        if marker == 0xFF:  # A fill byte, which may come before any marker.
            pos += 1
            continue
        if marker in _RESTART_MARKERS:
            if first_restart is None:
                first_restart = pos
            restarts += 1
            next_restart = (marker - _RESTART_MARKERS[0] + 1) % len(_RESTART_MARKERS)
        elif marker != 0x00 and not (resyncs and marker < _FIRST_RESYNC_STOP):
            first_interval_end = pos if first_restart is None else first_restart
            return _ScanData(
                pos,
                first_interval_end if resyncs else None,
                next_restart,
                restart_interval,
                restarts,
            )
        pos += 2
    return None
