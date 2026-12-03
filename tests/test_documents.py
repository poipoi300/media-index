"""Tests for document text extraction, fast Tesseract OCR, and optional DeepSeek-OCR 2 stage."""

from __future__ import annotations

import io
import shutil
import zipfile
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


def test_born_digital_pdf_skips_ocr_completely() -> None:
    if shutil.which("pdftotext") is None:
        pytest.skip("pdftotext not available")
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


def test_real_tesseract_ocr_on_screenshot_and_scanned_pdf() -> None:
    if shutil.which("tesseract") is None or shutil.which("pdftoppm") is None:
        pytest.skip("tesseract or pdftoppm not available")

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
