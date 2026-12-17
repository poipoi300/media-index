"""Image files decode only in the formats the indexer reads, whatever their bytes look like."""

from __future__ import annotations

import io
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from media_index import imaging
from media_index.store import IMAGE_EXTENSIONS


def _picture() -> Image.Image:
    y, x = np.mgrid[0:12, 0:16]
    return Image.fromarray(np.stack([x * 16, y * 20, (x + y) * 8], axis=-1).astype(np.uint8))


def _encoded(pillow_format: str, **params: object) -> bytes:
    buf = io.BytesIO()
    _picture().save(buf, format=pillow_format, **params)
    return buf.getvalue()


def _open_file_object(raw: bytes) -> Image.Image:
    return imaging.open_image(io.BytesIO(raw))


_OPENERS: dict[str, Callable[[bytes], object]] = {
    "image_size": imaging.image_size,
    "open_image": imaging.open_image,
    "open_image_file_object": _open_file_object,
    "open_image_for_embedding": imaging.open_image_for_embedding,
}


def test_decode_formats_are_those_of_the_image_extensions() -> None:
    by_extension = Image.registered_extensions()
    formats = {by_extension[suffix] for suffix in IMAGE_EXTENSIONS}
    assert set(imaging.DECODE_FORMATS) == formats
    assert set(imaging.DECODE_FORMATS) <= Image.OPEN.keys()


@pytest.mark.parametrize("suffix", sorted(IMAGE_EXTENSIONS))
def test_each_image_extension_still_decodes(suffix: str) -> None:
    raw = _encoded(Image.registered_extensions()[suffix])
    assert imaging.image_size(raw) == (16, 12)
    with imaging.open_image(raw) as img:
        img.load()
        assert img.size == (16, 12)
    with imaging.open_image_for_embedding(raw) as img:
        assert img.size == (16, 12)


def test_multi_picture_jpegs_still_decode() -> None:
    raw = _encoded("MPO", save_all=True, append_images=[_picture()])
    with imaging.open_image_for_embedding(raw) as img:
        assert img.format == "MPO"
        assert img.size == (16, 12)


@pytest.fixture
def external_programs(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Programs that decoding tried to run; each attempt fails instead of running."""
    started: list[object] = []

    def refuse(args: object, *_: object, **__: object) -> None:
        started.append(args)
        raise OSError("an image decode tried to run an external program")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    return started


@pytest.mark.parametrize("opener", list(_OPENERS.values()), ids=list(_OPENERS))
@pytest.mark.parametrize("pillow_format", ["EPS", "ICO", "PPM", "PCX", "SGI"])
def test_formats_outside_the_list_are_not_identified(
    pillow_format: str, opener: Callable[[bytes], object], external_programs: list[object]
) -> None:
    raw = _encoded(pillow_format)
    with Image.open(io.BytesIO(raw)) as unrestricted:
        assert unrestricted.format == pillow_format
    with pytest.raises(UnidentifiedImageError, match="cannot identify image file"):
        opener(raw)
    assert external_programs == []


def test_eps_named_as_a_photo_does_not_reach_ghostscript(
    tmp_path: Path, external_programs: list[object]
) -> None:
    path = tmp_path / "photo.jpg"
    path.write_bytes(_encoded("EPS"))
    with (
        path.open("rb") as fh,
        pytest.raises(UnidentifiedImageError, match="cannot identify image file"),
    ):
        imaging.open_image(fh)
    with pytest.raises(UnidentifiedImageError, match="cannot identify image file"):
        imaging.open_image_for_embedding(path.read_bytes())
    assert external_programs == []
