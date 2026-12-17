"""Pillow decode policy for the user's own image files, and the helpers that open them.

Importing this module installs the policy for the whole process: Pillow reads its truncated-image
tolerance from a module global, which is replaced with a flag that each thread sets for itself.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import IO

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
#: Formats whose decoder fills a cut picture from the top down, one MCU row at a time, which
#: is the fill ``_survived_past_first_band`` recognizes.
_TOLERATED_FORMATS = frozenset({"JPEG", "MPO"})
#: Pixel rows in the tallest JPEG MCU row (vertical sampling factor 4). After a cut, libjpeg
#: fills the rest of the picture one MCU row at a time, counting from the top, so bands of
#: this height lying wholly in that fill are identical at any MCU height and draft scale.
_FILL_PERIOD = 32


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
    the original error when nothing past the first band of rows of the picture survived.
    Damaged files in other formats are refused, as before.
    """
    img = _open_reduced(raw)
    try:
        img.load()
    except OSError as damage:
        tolerated = img.format in _TOLERATED_FORMATS
        img.close()
        if not tolerated:
            raise
        return _recover(raw, damage)
    return img


def _open_allowing_large_jpeg(raw: bytes) -> ImageFile.ImageFile:
    try:
        return Image.open(io.BytesIO(raw), formats=DECODE_FORMATS)
    except Image.DecompressionBombError:
        if not raw.startswith(b"\xff\xd8\xff"):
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
    whatever the draft scale, so that buffer is bounded as well as the decoded pixels.
    """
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
    """Decode a damaged file again on this thread with Pillow's truncated-image tolerance."""
    with _TOLERATE_DAMAGE.raised():
        img = _open_reduced(raw)
        img.load()
    if not _survived_past_first_band(img):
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
