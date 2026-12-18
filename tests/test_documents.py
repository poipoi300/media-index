"""Tests for document text extraction, fast Tesseract OCR, and optional DeepSeek-OCR 2 stage."""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from media_index.documents import (
    DocumentExtractionOptions,
    _parse_tesseract_tsv,
    chunk_text_with_offsets,
    extract_document_units,
    extract_image_ocr_unit,
    list_tesseract_languages,
    resolve_tesseract_language,
    should_attempt_ocr_image,
)


def _load_crisp_font(size: int = 36) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default(size=size)


def _render_text_image(lines: list[str], *, width: int = 1100, height: int = 360) -> Image.Image:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = _load_crisp_font(size=40)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0), font=font)
        y += 72
    return img


def _make_born_digital_pdf(page_texts: list[str]) -> bytes:
    """Create a minimal valid multi-page PDF with real selectable Helvetica text."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_ids: list[int] = []
    content_ids: list[int] = []
    next_id = 4
    for _ in page_texts:
        page_ids.append(next_id)
        content_ids.append(next_id + 1)
        next_id += 2

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>\nendobj\n".encode()
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    for pid, cid, text in zip(page_ids, content_ids, page_texts, strict=True):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 14 Tf 50 720 Td ({escaped}) Tj ET\n".encode("latin-1")
        objects.append(
            f"{pid} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>\n"
            f"endobj\n".encode()
        )
        objects.append(
            f"{cid} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"endstream\nendobj\n"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode())
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    return bytes(out)


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def _make_odt_bytes(paragraphs: list[str]) -> bytes:
    body = "".join(f"<text:p>{p}</text:p>" for p in paragraphs)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        f"<office:body><office:text>{body}</office:text></office:body>"
        "</office:document-content>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("content.xml", xml)
    return buf.getvalue()


def test_chunk_offsets_are_exact_slices() -> None:
    text = "\n\n".join(f"Paragraph {i}: token_{i:03d} " + ("abc " * 30) for i in range(12))
    chunks = chunk_text_with_offsets(text, max_chars=400, overlap_chars=80)
    assert len(chunks) >= 4
    for start, end, chunk in chunks:
        assert text[start:end] == chunk
    # Overlap guarantees consecutive chunks share coverage.
    assert chunks[1][0] < chunks[0][1]
    assert chunks[-1][1] == len(text)


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("empty.txt", "document"),
        ("empty.rtf", "document"),
        ("empty.html", "document"),
        ("empty.py", "code"),
    ],
)
def test_textless_document_yields_filename_placeholder(name: str, kind: str) -> None:
    """The indexer relies on every extraction returning at least one unit."""
    units = extract_document_units(Path(name), b"  \n")

    assert [(u.kind, u.unit_index, u.text, u.page) for u in units] == [(kind, 0, "", None)]


def test_born_digital_document_formats_extract_cleanly() -> None:
    md_units = extract_document_units(Path("notes.md"), b"# Notes\nExact code: ERR_MD_101\n")
    assert len(md_units) == 1
    assert "ERR_MD_101" in md_units[0].text
    assert md_units[0].char_start == 0
    assert md_units[0].char_end == len(md_units[0].text)

    html_raw = (
        b"<html><head><style>body{color:red}</style></head>"
        b"<body><h1>Report</h1><p>Alpha 99</p><script>bad()</script></body></html>"
    )
    html_units = extract_document_units(Path("report.html"), html_raw)
    assert "Alpha 99" in html_units[0].text
    assert "bad()" not in html_units[0].text
    assert "color:red" not in html_units[0].text

    docx_units = extract_document_units(
        Path("spec.docx"), _make_docx_bytes(["First paragraph", "Code DOCX_4040 here"])
    )
    assert "DOCX_4040" in docx_units[0].text

    odt_units = extract_document_units(
        Path("memo.odt"), _make_odt_bytes(["OpenDocument header", "Token ODT_7712"])
    )
    assert "ODT_7712" in odt_units[0].text

    rtf_raw = rb"{\rtf1\ansi{\fonttbl\f0 Arial;}Hello \b RTF_TOKEN_88\b0\par Second line}"
    rtf_units = extract_document_units(Path("letter.rtf"), rtf_raw)
    assert "RTF_TOKEN_88" in rtf_units[0].text
    assert "Arial" not in rtf_units[0].text


@pytest.mark.usefixtures("pdf_backend")
def test_born_digital_pdf_skips_ocr_completely() -> None:
    pdf_bytes = _make_born_digital_pdf(
        [
            "Page one contains architecture notes and calibration data.",
            "Page two records exact failure code ERR_DIGITAL_5521 for audit.",
        ]
    )
    ocr_calls = 0

    def fail_if_ocr_called(_img: bytes, _lang: str) -> tuple[str, None]:
        nonlocal ocr_calls
        ocr_calls += 1
        return "", None

    units = extract_document_units(
        Path("manual.pdf"),
        pdf_bytes,
        options=DocumentExtractionOptions(ocr_fn=fail_if_ocr_called),
    )
    assert len(units) == 2
    assert ocr_calls == 0
    assert units[0].page == 1
    assert "architecture notes" in units[0].text
    assert units[1].page == 2
    assert "ERR_DIGITAL_5521" in units[1].text
    assert not units[1].ocr_used


def test_solid_or_tiny_images_skip_ocr() -> None:
    tiny = io.BytesIO()
    Image.new("RGB", (24, 24), color=(200, 10, 10)).save(tiny, format="PNG")
    assert not should_attempt_ocr_image(tiny.getvalue())

    solid = io.BytesIO()
    Image.new("RGB", (256, 256), color=(120, 120, 120)).save(solid, format="PNG")
    assert not should_attempt_ocr_image(solid.getvalue())


@pytest.mark.usefixtures("pdf_backend")
def test_real_tesseract_ocr_on_screenshot_and_scanned_pdf() -> None:
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract not available")

    # 1) Screenshot PNG containing exact code and sentence.
    screenshot = _render_text_image(["FATAL ERROR CODE: KESTREL9042", "System restart needed"])
    png_buf = io.BytesIO()
    screenshot.save(png_buf, format="PNG")
    assert should_attempt_ocr_image(png_buf.getvalue())

    unit = extract_image_ocr_unit(png_buf.getvalue())
    assert unit.ocr_used is True
    assert unit.ocr_engine == "tesseract"
    assert "KESTREL9042" in unit.text.upper()
    assert "SYSTEM RESTART" in unit.text.upper()
    assert unit.box is not None
    x0, y0, x1, y1 = unit.box
    assert 0.0 <= x0 < x1 <= 1.0
    assert 0.0 <= y0 < y1 <= 1.0

    # 2) Image-only scanned 2-page PDF (no selectable text layer).
    page1 = _render_text_image(["COVER SHEET ARCHIVE", "BATCH 2026"])
    page2 = _render_text_image(["INVOICE REFERENCE: SCANNED4820", "AMOUNT DUE 420 USD"])
    pdf_buf = io.BytesIO()
    page1.save(pdf_buf, format="PDF", resolution=150.0, save_all=True, append_images=[page2])

    pdf_units = extract_document_units(Path("scan.pdf"), pdf_buf.getvalue())
    assert len(pdf_units) == 2
    assert pdf_units[1].page == 2
    assert pdf_units[1].ocr_used is True
    assert "SCANNED4820" in pdf_units[1].text.upper()
    assert pdf_units[1].box is not None


def test_deepseek_ocr_stage_is_strictly_opt_in_or_low_char_gated() -> None:
    class StubDeepSeek:
        def __init__(self) -> None:
            self.calls: list[int | None] = []

        def extract_markdown(self, image_bytes: bytes, *, page: int | None = None) -> str:
            _ = image_bytes
            self.calls.append(page)
            return "| Col A | Col B |\n| --- | --- |\n| DEEPSEEK_TABLE_99 | OK |"

    screenshot = _render_text_image(["Simple line"])
    png_buf = io.BytesIO()
    screenshot.save(png_buf, format="PNG")

    # Sufficient fast-OCR text + opt-in False => DeepSeek NOT called.
    ds_off = StubDeepSeek()
    u_fast = extract_image_ocr_unit(
        png_buf.getvalue(),
        options=DocumentExtractionOptions(
            ocr_fn=lambda _b, _l: (
                "A sufficiently long OCR paragraph with plenty of characters.",
                None,
            ),
            deepseek_ocr_enabled=False,
            deepseek_stage=ds_off,
        ),
    )
    assert ds_off.calls == []
    assert u_fast.ocr_engine == "custom_ocr"

    # Explicit opt-in True => DeepSeek IS called.
    ds_on = StubDeepSeek()
    u_ds = extract_image_ocr_unit(
        png_buf.getvalue(),
        options=DocumentExtractionOptions(
            ocr_fn=lambda _b, _l: ("Short OCR text", None),
            deepseek_ocr_enabled=True,
            deepseek_stage=ds_on,
        ),
    )
    assert ds_on.calls == [None]
    assert u_ds.ocr_engine == "deepseek-ocr-2"
    assert "DEEPSEEK_TABLE_99" in u_ds.text


def test_resolve_tesseract_language_warns_once_per_missing_request(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import media_index.documents as docs

    monkeypatch.setattr(docs, "_CACHED_TESSERACT_LANGS", ("afr",))
    monkeypatch.setattr(docs, "_WARNED_TESSERACT_FALLBACKS", set())
    with caplog.at_level("WARNING", logger="media_index.documents"):
        assert resolve_tesseract_language("eng") == "afr"
        assert resolve_tesseract_language("eng") == "afr"
        assert resolve_tesseract_language("eng") == "afr"

    warnings = [r.message for r in caplog.records if "not installed" in r.message]
    assert len(warnings) == 1

    # Refreshing installed languages clears the warning deduplication cache.
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    assert list_tesseract_languages(refresh=True) == ()
    assert not docs._WARNED_TESSERACT_FALLBACKS


def test_parse_tesseract_tsv_drops_artwork_noise_and_keeps_real_text() -> None:
    header = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
        "left\ttop\twidth\theight\tconf\ttext\n"
    )
    noise_tsv = header + "\n".join(
        [
            "5\t1\t1\t1\t1\t1\t10\t10\t20\t20\t35.0\t-",
            "5\t1\t1\t1\t1\t2\t40\t10\t20\t20\t42.0\tA",
            "5\t1\t1\t1\t1\t3\t70\t10\t20\t20\t28.0\t3\\",
            "5\t1\t1\t1\t1\t4\t100\t10\t20\t20\t31.0\t@;",
            "5\t1\t1\t1\t2\t1\t10\t50\t20\t20\t45.0\tp/",
            "5\t1\t1\t1\t2\t2\t40\t50\t20\t20\t55.0\t$!",
        ]
    )
    noise_text, noise_box = _parse_tesseract_tsv(noise_tsv, 400, 400)
    assert noise_text == ""
    assert noise_box is None

    # High-confidence pure-punctuation / single-char scatter from illustrations is also rejected.
    scatter_tsv = header + "\n".join(
        [
            "5\t1\t1\t1\t1\t1\t10\t10\t15\t15\t70.0\tT",
            "5\t1\t1\t1\t1\t2\t30\t10\t15\t15\t75.0\t$",
            "5\t1\t1\t1\t1\t3\t50\t10\t15\t15\t68.0\t4!{",
        ]
    )
    scatter_text, scatter_box = _parse_tesseract_tsv(scatter_tsv, 400, 400)
    assert scatter_text == ""
    assert scatter_box is None

    # Real text and short error codes pass cleanly with accurate union box.
    real_tsv = header + "\n".join(
        [
            "5\t1\t1\t1\t1\t1\t40\t80\t120\t30\t92.0\tERR_42",
            "5\t1\t1\t1\t1\t2\t170\t80\t110\t30\t88.0\tready",
            "5\t1\t1\t1\t2\t1\t40\t120\t20\t20\t25.0\t~",
        ]
    )
    real_text, real_box = _parse_tesseract_tsv(real_tsv, 400, 400)
    assert real_text == "ERR_42 ready"
    assert real_box == (0.1, 0.2, 0.7, 0.275)


def test_run_tesseract_ocr_native_passthrough_omp_limit_and_bmp_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any

    import media_index.documents as docs

    monkeypatch.setattr(docs, "_CACHED_TESSERACT_LANGS", ("eng",))
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)

    tsv_ok = (
        b"level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
        b"left\ttop\twidth\theight\tconf\ttext\n"
        b"5\t1\t1\t1\t1\t1\t10\t20\t80\t30\t95.0\tTOKEN99\n"
    )

    seen_payloads: list[bytes] = []
    seen_envs: list[dict[str, str] | None] = []
    fail_first = False

    def fake_run(
        cmd: list[str],
        *,
        input: bytes,
        env: dict[str, str] | None = None,
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[bytes]:
        nonlocal fail_first
        seen_payloads.append(input)
        seen_envs.append(env)
        if fail_first:
            fail_first = False
            return subprocess.CompletedProcess(cmd, 1, b"", b"corrupt stream")
        return subprocess.CompletedProcess(cmd, 0, tsv_ok, b"")

    monkeypatch.setattr(subprocess, "run", fake_run)

    # 1) Standard PNG passes original bytes directly (no PNG re-encode) with OMP_THREAD_LIMIT=1.
    img = _render_text_image(["TOKEN99"], width=200, height=100)
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    png_raw = png_buf.getvalue()

    text, box = docs.run_tesseract_ocr(png_raw)
    assert text == "TOKEN99"
    assert box == (0.05, 0.2, 0.45, 0.5)
    assert len(seen_payloads) == 1
    assert seen_payloads[0] == png_raw
    assert seen_envs[0] is not None and seen_envs[0].get("OMP_THREAD_LIMIT") == "1"

    # 2) Exotic format (GIF) and EXIF-rotated JPEG transcode to fast uncompressed BMP.
    seen_payloads.clear()
    gif_buf = io.BytesIO()
    img.save(gif_buf, format="GIF")
    text_gif, _ = docs.run_tesseract_ocr(gif_buf.getvalue())
    assert text_gif == "TOKEN99"
    assert len(seen_payloads) == 1 and seen_payloads[0].startswith(b"BM")

    seen_payloads.clear()
    exif = Image.Exif()
    exif[0x0112] = 6
    rot_buf = io.BytesIO()
    img.save(rot_buf, format="JPEG", exif=exif)
    text_rot, _ = docs.run_tesseract_ocr(rot_buf.getvalue())
    assert text_rot == "TOKEN99"
    assert len(seen_payloads) == 1 and seen_payloads[0].startswith(b"BM")

    # 3) If native passthrough fails (rc != 0), fallback retries with uncompressed BMP.
    seen_payloads.clear()
    fail_first = True
    text_fb, _ = docs.run_tesseract_ocr(png_raw)
    assert text_fb == "TOKEN99"
    assert len(seen_payloads) == 2
    assert seen_payloads[0] == png_raw
    assert seen_payloads[1].startswith(b"BM")

    # 4) Alpha-bearing images (RGBA, LA, palette tRNS) route through RGB BMP so transparent
    # pixels are not composited onto white by Leptonica.
    seen_payloads.clear()
    rgba = Image.new("RGBA", (200, 100), color=(0, 0, 0, 0))
    rgba_buf = io.BytesIO()
    rgba.save(rgba_buf, format="PNG")
    docs.run_tesseract_ocr(rgba_buf.getvalue())
    assert len(seen_payloads) == 1 and seen_payloads[0].startswith(b"BM")

    seen_payloads.clear()
    pal = Image.new("P", (200, 100), color=0)
    pal.putpalette([0, 0, 0, 255, 255, 255] + [0] * (254 * 3))
    pal_buf = io.BytesIO()
    pal.save(pal_buf, format="PNG", transparency=0)
    docs.run_tesseract_ocr(pal_buf.getvalue())
    assert len(seen_payloads) == 1 and seen_payloads[0].startswith(b"BM")


def test_real_tesseract_ocr_preserves_rgb_text_on_transparent_rgba_png() -> None:
    if shutil.which("tesseract") is None:
        pytest.skip("tesseract not available")
    # White text on transparent black background: convert("RGB") preserves white-on-black
    # contrast, whereas raw Leptonica passthrough would composite onto white and drop the text.
    rgba = Image.new("RGBA", (900, 220), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    font = _load_crisp_font(size=44)
    draw.text((40, 70), "ALPHA GUARD 7319", fill=(255, 255, 255, 255), font=font)
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")

    unit = extract_image_ocr_unit(buf.getvalue())
    assert unit.ocr_used is True
    assert "ALPHA" in unit.text.upper()
    assert "7319" in unit.text.upper()


@pytest.mark.usefixtures("no_pdf_backends")
def test_pdf_without_backends_yields_filename_placeholder_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw = _make_born_digital_pdf(["Quarterly report KESTREL9042"])

    with caplog.at_level("WARNING", logger="media_index.documents"):
        first = extract_document_units(Path("report.pdf"), raw)
        second = extract_document_units(Path("other.pdf"), raw)

    for units in (first, second):
        (unit,) = units
        assert unit.kind == "pdf"
        assert unit.unit_index == 0
        assert unit.text == ""
        assert unit.page is None
        assert unit.page_image_bytes is None
    warnings = [r.getMessage() for r in caplog.records if "PDF" in r.getMessage()]
    assert len(warnings) == 1
    assert "pypdfium2" in warnings[0]
    assert "poppler" in warnings[0]


def _pdf_cut_before_first_page() -> bytes:
    raw = _make_born_digital_pdf(["Quarterly report KESTREL9042"])
    return raw[: raw.index(b"4 0 obj")]


@pytest.mark.parametrize(
    "make_raw",
    [
        lambda: b"not a pdf at all" * 8,
        _pdf_cut_before_first_page,
        # Neither pypdfium2 nor poppler opens a PDF whose page tree is empty.
        lambda: _make_born_digital_pdf([]),
    ],
    ids=["garbage", "cut_before_first_page", "zero_pages"],
)
@pytest.mark.usefixtures("pdf_backend")
def test_unreadable_pdf_raises_under_either_backend(make_raw: Callable[[], bytes]) -> None:
    """A PDF the installed backend cannot open fails the same way under pypdfium2 and poppler."""
    with pytest.raises(RuntimeError, match=r"could not read the PDF|Failed to load document"):
        extract_document_units(Path("broken.pdf"), make_raw())


_PDFINFO_ONE_PAGE = subprocess.CompletedProcess(["pdfinfo"], 0, b"Pages:           1\n", b"")


def _fake_poppler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pdftotext: subprocess.CompletedProcess[bytes] | None,
    pdfinfo: subprocess.CompletedProcess[bytes] = _PDFINFO_ONE_PAGE,
) -> None:
    """Hide pypdfium2 and answer poppler's tools with these results (``None``: not installed)."""
    results = {"pdftotext": pdftotext, "pdfinfo": pdfinfo}

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        result = results[cmd[0]]
        assert result is not None
        return result

    def fake_which(cmd: str) -> str | None:
        return None if cmd in results and results[cmd] is None else f"/usr/bin/{cmd}"

    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    monkeypatch.setattr(shutil, "which", fake_which)
    monkeypatch.setattr(subprocess, "run", fake_run)


def test_poppler_read_error_keeps_only_a_short_stderr_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    import media_index.documents as docs

    noise = b"".join(b"Syntax Error (%d): Unknown operator 'X'\n" % i for i in range(5000))
    failed = subprocess.CompletedProcess(
        ["pdftotext"], 1, b"", noise + b"Syntax Error: Couldn't read xref table\n"
    )
    _fake_poppler(monkeypatch, pdftotext=failed)

    with pytest.raises(RuntimeError) as excinfo:
        extract_document_units(Path("broken.pdf"), b"%PDF-1.4\n")

    message = str(excinfo.value)
    assert message.startswith("pdftotext could not read the PDF (exit 1): ")
    assert message.endswith("Couldn't read xref table")
    tail = message.removeprefix("pdftotext could not read the PDF (exit 1): ")
    assert len(tail) <= docs._POPPLER_STDERR_TAIL_CHARS


def test_pdftotext_permission_refusal_falls_back_to_page_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exit 3 means copying text is forbidden, not that the PDF is unreadable: pages are OCR'd."""
    refused = subprocess.CompletedProcess(["pdftotext"], 3, b"", b"Permission Error\n")
    _fake_poppler(monkeypatch, pdftotext=refused)
    monkeypatch.setattr("media_index.documents._render_pdf_page_png", lambda *_a, **_k: b"page-png")
    opts = DocumentExtractionOptions(ocr_fn=lambda _img, _lang: ("SCANNED TEXT", None))

    units = extract_document_units(Path("locked.pdf"), b"%PDF-1.4\n", options=opts)

    assert [(u.page, u.text, u.ocr_used) for u in units] == [(1, "SCANNED TEXT", True)]


def test_pdfinfo_failure_without_pdftotext_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """With only pdfinfo installed, its refusal is the poppler verdict on the PDF."""
    failed = subprocess.CompletedProcess(["pdfinfo"], 1, b"", b"Couldn't read xref table\n")
    _fake_poppler(monkeypatch, pdftotext=None, pdfinfo=failed)

    with pytest.raises(RuntimeError, match=r"^pdfinfo could not read the PDF \(exit 1\)"):
        extract_document_units(Path("broken.pdf"), b"%PDF-1.4\n")
