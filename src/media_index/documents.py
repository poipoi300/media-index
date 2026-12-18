"""Document text extraction, fast OCR (Tesseract), and optional DeepSeek-OCR 2 stage."""

from __future__ import annotations

import io
import logging
import os
import re
import shutil
import subprocess
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Protocol
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from media_index.imaging import open_image

logger = logging.getLogger(__name__)

PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})

DOCUMENT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".markdown",
        ".txt",
        ".rst",
        ".org",
        ".html",
        ".htm",
        ".rtf",
        ".docx",
        ".odt",
        ".csv",
        ".tsv",
    }
)

CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".pyi",
        ".rs",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".mjs",
        ".cjs",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".go",
        ".java",
        ".kt",
        ".rb",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
        ".css",
        ".scss",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".xml",
        ".lua",
        ".nix",
    }
)

OcrCallable = Callable[[bytes, str], tuple[str, tuple[float, float, float, float] | None]]


@dataclass(frozen=True, slots=True)
class ExtractedUnit:
    """One searchable text/visual unit extracted from a document, PDF page, or image."""

    unit_index: int
    kind: str  # "pdf" | "document" | "code" | "image"
    text: str
    page: int | None = None
    box: tuple[float, float, float, float] | None = None
    char_start: int | None = None
    char_end: int | None = None
    ocr_used: bool = False
    ocr_engine: str | None = None
    page_image_bytes: bytes | None = None


class DeepSeekOcrStage(Protocol):
    """Optional opt-in DeepSeek-OCR 2 stage for complex multi-column scans and tables."""

    def extract_markdown(self, image_bytes: bytes, *, page: int | None = None) -> str: ...


@dataclass(frozen=True, slots=True)
class DocumentExtractionOptions:
    """Configurable knobs for document text extraction and OCR."""

    enable_ocr: bool = True
    ocr_languages: str = "eng"
    ocr_fallback_to_installed: bool = True
    min_pdf_page_chars: int = 24
    pdf_render_dpi: int = 150
    max_chunk_chars: int = 1500
    chunk_overlap_chars: int = 200
    deepseek_ocr_enabled: bool = False
    deepseek_low_char_threshold: int = 40
    ocr_timeout_s: float = 15.0
    ocr_fn: OcrCallable | None = None
    deepseek_stage: DeepSeekOcrStage | None = None


def chunk_text_with_offsets(
    text: str,
    *,
    max_chars: int = 1500,
    overlap_chars: int = 200,
) -> list[tuple[int, int, str]]:
    """Split ``text`` into bounded stretches returning exact ``(char_start, char_end, slice)``.

    Every returned tuple satisfies ``text[char_start:char_end] == slice`` so
    downstream callers can map matches back to exact character offsets.
    """
    if not text or not text.strip():
        return []
    limit = max(64, int(max_chars))
    overlap = max(0, min(int(overlap_chars), limit // 2))
    n = len(text)
    if n <= limit:
        return [(0, n, text)]

    chunks: list[tuple[int, int, str]] = []
    start = 0
    while start < n:
        end = min(n, start + limit)
        if end < n:
            # Prefer paragraph, then newline, then whitespace boundary in the trailing 35%.
            floor = start + int(limit * 0.65)
            split_at = text.rfind("\n\n", floor, end)
            if split_at != -1:
                end = split_at + 2
            else:
                split_at = text.rfind("\n", floor, end)
                if split_at != -1:
                    end = split_at + 1
                else:
                    split_at = text.rfind(" ", floor, end)
                    if split_at != -1:
                        end = split_at + 1
        chunk = text[start:end]
        if chunk.strip():
            chunks.append((start, end, chunk))
        if end >= n:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


class _HtmlTextExtractor(HTMLParser):
    _SKIP_TAGS: frozenset[str] = frozenset({"script", "style", "noscript", "template"})
    _BLOCK_TAGS: frozenset[str] = frozenset(
        {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and lower in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and lower in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def extract_html_text(raw_html: str) -> str:
    """Extract readable text from an HTML document, excluding script/style blocks."""
    parser = _HtmlTextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


def extract_docx_text(raw_bytes: bytes) -> str:
    """Extract paragraph text from a ``.docx`` OOXML archive using stdlib only."""
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        try:
            xml_bytes = zf.read("word/document.xml")
        except KeyError as exc:
            raise ValueError("DOCX archive is missing word/document.xml") from exc
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for para in root.iter(f"{w_ns}p"):
        runs: list[str] = []
        for elem in para.iter():
            if elem.tag == f"{w_ns}t" and elem.text:
                runs.append(elem.text)
            elif elem.tag == f"{w_ns}tab":
                runs.append("\t")
            elif elem.tag in (f"{w_ns}br", f"{w_ns}cr"):
                runs.append("\n")
        joined = "".join(runs).strip()
        if joined:
            paragraphs.append(joined)
    return "\n".join(paragraphs)


def extract_odt_text(raw_bytes: bytes) -> str:
    """Extract paragraph and heading text from an ``.odt`` OpenDocument archive."""
    text_ns = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        try:
            xml_bytes = zf.read("content.xml")
        except KeyError as exc:
            raise ValueError("ODT archive is missing content.xml") from exc
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag in (f"{text_ns}p", f"{text_ns}h"):
            content = "".join(elem.itertext()).strip()
            if content:
                paragraphs.append(content)
    return "\n".join(paragraphs)


_RTF_SKIP_DESTINATIONS: frozenset[str] = frozenset(
    {
        "fonttbl",
        "colortbl",
        "stylesheet",
        "info",
        "pict",
        "object",
        "header",
        "footer",
        "footnote",
        "fldinst",
        "listtable",
        "listoverridetable",
        "revtbl",
        "rsidtbl",
        "generator",
    }
)
_RTF_TOKEN_RE = re.compile(
    r"\\([a-zA-Z]+)(-?\d+)?[ ]?|\\'([0-9a-fA-F]{2})|\\([^a-zA-Z])|([{}])|([^\\{}]+)"
)


def extract_rtf_text(raw_rtf: str) -> str:
    """Strip RTF control words and destination groups into readable plain text."""
    out: list[str] = []
    stack: list[tuple[int, bool]] = []
    uc_skip = 1
    ignorable = False
    skip_chars = 0

    for match in _RTF_TOKEN_RE.finditer(raw_rtf):
        word, param, hex_byte, escaped, brace, text = match.groups()
        if brace == "{":
            stack.append((uc_skip, ignorable))
            continue
        if brace == "}":
            if stack:
                uc_skip, ignorable = stack.pop()
            continue
        if escaped is not None:
            if escaped == "*":
                ignorable = True
            elif not ignorable:
                if escaped in ("\\", "{", "}"):
                    out.append(escaped)
                elif escaped == "~":
                    out.append(" ")
                elif escaped == "\n" or escaped == "\r":
                    out.append("\n")
            continue
        if hex_byte is not None:
            if skip_chars > 0:
                skip_chars -= 1
            elif not ignorable:
                out.append(bytes([int(hex_byte, 16)]).decode("cp1252", errors="replace"))
            continue
        if word is not None:
            if word in _RTF_SKIP_DESTINATIONS:
                ignorable = True
            elif word == "uc" and param is not None:
                uc_skip = max(0, int(param))
            elif not ignorable:
                if word in ("par", "line"):
                    out.append("\n")
                elif word == "tab":
                    out.append("\t")
                elif word == "u" and param is not None:
                    code = int(param)
                    if code < 0:
                        code += 65536
                    out.append(chr(code))
                    skip_chars = uc_skip
            continue
        if text is not None and not ignorable:
            cleaned = text.replace("\r", "").replace("\n", "")
            if skip_chars > 0:
                cleaned = cleaned[skip_chars:]
                skip_chars = 0
            if cleaned:
                out.append(cleaned)

    lines = [line.strip() for line in "".join(out).splitlines()]
    return "\n".join(line for line in lines if line)


_TESSERACT_NATIVE_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG", "WEBP", "BMP", "TIFF"})
# Exclude alpha-bearing modes (RGBA/LA) and tRNS transparency so Leptonica does not composite
# transparent pixels onto white differently from Pillow's ``convert("RGB")`` path.
_TESSERACT_PASSTHROUGH_MODES: frozenset[str] = frozenset({"RGB", "L", "1", "P"})
_EXIF_ORIENTATION_TAG = 0x0112


def _tesseract_env() -> dict[str, str]:
    """Return subprocess environment with single-threaded OpenMP for parallel OCR pools."""
    env = os.environ.copy()
    env.setdefault("OMP_THREAD_LIMIT", "1")
    return env


def _is_raw_tesseract_passthrough(img: Image.Image) -> bool:
    """Return True when Leptonica can read the original bytes directly without re-encoding."""
    fmt = img.format
    if fmt not in _TESSERACT_NATIVE_FORMATS:
        return False
    if getattr(img, "is_animated", False):
        return False
    if img.mode not in _TESSERACT_PASSTHROUGH_MODES:
        return False
    if "transparency" in img.info:
        return False
    if fmt in {"JPEG", "TIFF", "WEBP"}:
        try:
            if img.getexif().get(_EXIF_ORIENTATION_TAG, 1) != 1:
                return False
        except Exception:
            return False
    return True


def _inspect_image_for_ocr(
    image_bytes: bytes,
    *,
    min_side: int = 48,
    min_std: float = 1.0,
) -> tuple[bool, int, int, bool]:
    """Inspect an image once, returning ``(should_ocr, width, height, raw_passthrough_safe)``."""
    try:
        with open_image(image_bytes) as img:
            width, height = img.size
            if width < min_side or height < min_side:
                return False, width, height, False
            raw_safe = _is_raw_tesseract_passthrough(img)
            if img.mode in ("RGB", "L") and max(width, height) > 512:
                img.draft("L", (512, 512))
                img.thumbnail((512, 512))
            gray = img.convert("L")
            if max(gray.size) > 512:
                gray.thumbnail((512, 512))
            arr = np.asarray(gray, dtype=np.float32)
    except Exception:
        return False, 0, 0, False
    return float(arr.std()) >= min_std, width, height, raw_safe


def should_attempt_ocr_image(
    image_bytes: bytes,
    *,
    min_side: int = 48,
    min_std: float = 1.0,
) -> bool:
    """Return True when an image is large and high-contrast enough to contain text."""
    should_ocr, _, _, _ = _inspect_image_for_ocr(image_bytes, min_side=min_side, min_std=min_std)
    return should_ocr


_CACHED_TESSERACT_LANGS: tuple[str, ...] | None = None
_WARNED_TESSERACT_FALLBACKS: set[tuple[str, tuple[str, ...]]] = set()


def list_tesseract_languages(*, refresh: bool = False) -> tuple[str, ...]:
    """Return installed Tesseract language codes (excluding ``osd``)."""
    global _CACHED_TESSERACT_LANGS
    if refresh:
        _WARNED_TESSERACT_FALLBACKS.clear()
    if _CACHED_TESSERACT_LANGS is not None and not refresh:
        return _CACHED_TESSERACT_LANGS
    if shutil.which("tesseract") is None:
        _CACHED_TESSERACT_LANGS = ()
        return ()
    proc = subprocess.run(
        ["tesseract", "--list-langs"],
        capture_output=True,
        text=True,
        check=False,
        timeout=5.0,
    )
    if proc.returncode != 0:
        _CACHED_TESSERACT_LANGS = ()
        return ()
    langs: list[str] = []
    for line in proc.stdout.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.lower().startswith("list of available"):
            continue
        if cleaned == "osd":
            continue
        langs.append(cleaned)
    _CACHED_TESSERACT_LANGS = tuple(langs)
    return _CACHED_TESSERACT_LANGS


def resolve_tesseract_language(
    requested: str,
    *,
    fallback_to_installed: bool = True,
) -> str | None:
    """Resolve a ``+``-delimited language string against installed Tesseract models."""
    available = list_tesseract_languages()
    if not available:
        return None
    available_set = set(available)
    req_parts = [part.strip() for part in requested.split("+") if part.strip()]
    matched = [part for part in req_parts if part in available_set]
    if matched:
        return "+".join(matched)
    if fallback_to_installed:
        fallback = available[0]
        warn_key = (requested, available)
        if warn_key not in _WARNED_TESSERACT_FALLBACKS:
            _WARNED_TESSERACT_FALLBACKS.add(warn_key)
            logger.warning(
                "Requested Tesseract language(s) %r not installed (available: %s); "
                "falling back to %r",
                requested,
                ", ".join(available),
                fallback,
            )
        return fallback
    raise RuntimeError(
        f"Requested Tesseract language(s) {requested!r} not installed; available: {available}"
    )


def _is_coherent_ocr_text(tokens: list[str]) -> bool:
    """Reject isolated symbol/character hallucinations from non-text photos and artwork."""
    if not tokens:
        return False
    has_word = any(
        sum(ch.isalpha() for ch in token) >= 2 or sum(ch.isalnum() for ch in token) >= 3
        for token in tokens
    )
    if not has_word:
        return False
    non_space = "".join(tokens)
    alnum_count = sum(ch.isalnum() for ch in non_space)
    return alnum_count >= 3 and (alnum_count / len(non_space)) >= 0.6


def _parse_tesseract_tsv(
    tsv_text: str,
    width: int,
    height: int,
    *,
    min_conf: float = 50.0,
) -> tuple[str, tuple[float, float, float, float] | None]:
    """Parse Tesseract TSV output into cleaned text and normalized union bounding box."""
    lines_by_key: dict[tuple[int, int, int], list[str]] = {}
    kept_tokens: list[str] = []
    x0_min: float | None = None
    y0_min: float | None = None
    x1_max: float | None = None
    y1_max: float | None = None

    rows = tsv_text.splitlines()
    for row in rows[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        word = cols[11].strip()
        if not word or not any(ch.isalnum() for ch in word):
            continue
        try:
            conf = float(cols[10])
            block_num = int(cols[2])
            par_num = int(cols[3])
            line_num = int(cols[4])
            left = int(cols[6])
            top = int(cols[7])
            w = int(cols[8])
            h = int(cols[9])
        except ValueError:
            continue
        if conf < min_conf:
            continue
        key = (block_num, par_num, line_num)
        lines_by_key.setdefault(key, []).append(word)
        kept_tokens.append(word)
        if width > 0 and height > 0 and w > 0 and h > 0:
            nx0 = max(0.0, min(1.0, left / width))
            ny0 = max(0.0, min(1.0, top / height))
            nx1 = max(0.0, min(1.0, (left + w) / width))
            ny1 = max(0.0, min(1.0, (top + h) / height))
            x0_min = nx0 if x0_min is None else min(x0_min, nx0)
            y0_min = ny0 if y0_min is None else min(y0_min, ny0)
            x1_max = nx1 if x1_max is None else max(x1_max, nx1)
            y1_max = ny1 if y1_max is None else max(y1_max, ny1)

    if not _is_coherent_ocr_text(kept_tokens):
        return "", None

    ordered_lines = [" ".join(lines_by_key[k]) for k in sorted(lines_by_key)]
    text = "\n".join(line for line in ordered_lines if line)
    if x0_min is None or y0_min is None or x1_max is None or y1_max is None:
        return text, None
    return text, (round(x0_min, 4), round(y0_min, 4), round(x1_max, 4), round(y1_max, 4))


def _encode_image_to_bmp(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="BMP")
    return buf.getvalue()


def _encode_uncompressed_bmp(image_bytes: bytes) -> tuple[bytes, int, int] | None:
    """Transcode exotic, alpha-bearing, or EXIF-rotated images to uncompressed RGB BMP."""
    try:
        with open_image(image_bytes) as img:
            width, height = img.size
            return _encode_image_to_bmp(img), width, height
    except Exception:
        return None


def _exec_tesseract_tsv(
    payload: bytes,
    *,
    lang: str,
    timeout_s: float,
) -> tuple[int, bytes] | None:
    try:
        proc = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", lang, "--psm", "6", "tsv"],
            input=payload,
            capture_output=True,
            check=False,
            timeout=timeout_s,
            env=_tesseract_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.returncode, proc.stdout


def run_tesseract_ocr(
    image_bytes: bytes,
    *,
    languages: str = "eng",
    fallback_to_installed: bool = True,
    timeout_s: float = 15.0,
    _preinspected: tuple[int, int, bool] | None = None,
) -> tuple[str, tuple[float, float, float, float] | None]:
    """Run fast local Tesseract OCR on image bytes, returning ``(text, normalized_box)``."""
    lang = resolve_tesseract_language(languages, fallback_to_installed=fallback_to_installed)
    if lang is None:
        return "", None

    bmp_bytes: bytes | None = None
    if _preinspected is not None:
        width, height, raw_safe = _preinspected
    else:
        try:
            with open_image(image_bytes) as img:
                width, height = img.size
                raw_safe = _is_raw_tesseract_passthrough(img)
                if not raw_safe:
                    bmp_bytes = _encode_image_to_bmp(img)
        except Exception:
            return "", None

    if raw_safe:
        result = _exec_tesseract_tsv(image_bytes, lang=lang, timeout_s=timeout_s)
        if result is None:
            return "", None
        returncode, stdout = result
        if returncode == 0:
            return _parse_tesseract_tsv(stdout.decode("utf-8", errors="replace"), width, height)
        # Rare corrupt/unsupported stream variant: fall back to a decoded RGB BMP.
        encoded = _encode_uncompressed_bmp(image_bytes)
        if encoded is None:
            return "", None
        bmp_bytes, width, height = encoded
    elif bmp_bytes is None:
        encoded = _encode_uncompressed_bmp(image_bytes)
        if encoded is None:
            return "", None
        bmp_bytes, width, height = encoded

    result = _exec_tesseract_tsv(bmp_bytes, lang=lang, timeout_s=timeout_s)
    if result is None or result[0] != 0:
        return "", None
    return _parse_tesseract_tsv(result[1].decode("utf-8", errors="replace"), width, height)


#: Poppler tools that read a PDF's pages; ``pdftoppm`` only renders pages these have counted.
_POPPLER_PAGE_TOOLS: tuple[str, ...] = ("pdftotext", "pdfinfo")
#: Poppler's exit code for a permission error, such as a PDF that forbids copying its text.
_POPPLER_EXIT_PERMISSION = 3
#: Most stderr characters kept in a poppler read error, which is stored as the file's failure.
_POPPLER_STDERR_TAIL_CHARS = 500
_WARNED_NO_PDF_BACKEND = False


def pdf_backend_available() -> bool:
    """Whether pypdfium2 or poppler can read a PDF's pages on this machine."""
    try:
        import pypdfium2  # noqa: F401
    except ImportError:
        return any(shutil.which(tool) is not None for tool in _POPPLER_PAGE_TOOLS)
    return True


def _poppler_read_error(tool: str, proc: subprocess.CompletedProcess[bytes]) -> RuntimeError:
    """The error for a PDF poppler cannot open, as pypdfium2 raises ``PdfiumError`` for one.

    Only the end of stderr is kept: poppler can write megabytes of warnings, some quoting the file.
    """
    stderr = proc.stderr.decode("utf-8", errors="replace").strip()
    tail = "\n".join(stderr.splitlines()[-3:])[-_POPPLER_STDERR_TAIL_CHARS:]
    detail = f": {tail}" if tail else ""
    return RuntimeError(f"{tool} could not read the PDF (exit {proc.returncode}){detail}")


def _extract_pdf_born_digital_pages(raw_bytes: bytes) -> list[str]:
    """Extract per-page text from a PDF via pypdfium2 (if installed) or pdftotext."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None

    if pdfium is not None:
        doc = pdfium.PdfDocument(raw_bytes)
        pages: list[str] = []
        try:
            for idx in range(len(doc)):
                page = doc[idx]
                textpage = page.get_textpage()
                pages.append(textpage.get_text_bounded().strip())
                textpage.close()
                page.close()
        finally:
            doc.close()
        return pages

    if shutil.which("pdftotext") is None:
        return []
    proc = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", "-", "-"],
        input=raw_bytes,
        capture_output=True,
        check=False,
        timeout=30.0,
    )
    if proc.returncode == _POPPLER_EXIT_PERMISSION:
        # Copying text is forbidden; pdfium ignores that flag, so read the pages by OCR instead.
        return []
    if proc.returncode != 0:
        raise _poppler_read_error("pdftotext", proc)
    raw_text = proc.stdout.decode("utf-8", errors="replace")
    # pdftotext emits a trailing form-feed after the final page.
    parts = raw_text.split("\x0c")
    if parts and parts[-1] == "":
        parts = parts[:-1]
    return [part.strip() for part in parts]


def _render_pdf_page_png(raw_bytes: bytes, page_num: int, *, dpi: int = 150) -> bytes | None:
    """Render a single 1-indexed PDF page to PNG bytes via pypdfium2 or pdftoppm."""
    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None

    if pdfium is not None:
        doc = pdfium.PdfDocument(raw_bytes)
        try:
            if page_num < 1 or page_num > len(doc):
                return None
            page = doc[page_num - 1]
            bitmap = page.render(scale=dpi / 72.0)
            pil_img = bitmap.to_pil()
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            page.close()
            return buf.getvalue()
        finally:
            doc.close()

    if shutil.which("pdftoppm") is None:
        return None
    proc = subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            str(dpi),
            "-f",
            str(page_num),
            "-l",
            str(page_num),
        ],
        input=raw_bytes,
        capture_output=True,
        check=False,
        timeout=30.0,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    return proc.stdout


def _pdf_page_count(raw_bytes: bytes) -> int:
    """Return total PDF page count via pypdfium2 or pdfinfo, else 0 for the caller to count.

    Raises ``RuntimeError`` when the backend cannot open the PDF.
    """
    try:
        import pypdfium2 as pdfium
    except ImportError:
        pdfium = None
    if pdfium is not None:
        doc = pdfium.PdfDocument(raw_bytes)
        try:
            return len(doc)
        finally:
            doc.close()
    if shutil.which("pdfinfo") is not None:
        proc = subprocess.run(
            ["pdfinfo", "-"],
            input=raw_bytes,
            capture_output=True,
            check=False,
            timeout=10.0,
        )
        if proc.returncode == 0:
            for line in proc.stdout.decode("utf-8", errors="replace").splitlines():
                if line.startswith("Pages:"):
                    try:
                        return max(0, int(line.split(":", 1)[1].strip()))
                    except ValueError:
                        pass
        else:
            raise _poppler_read_error("pdfinfo", proc)
    # The caller counts the pages pdftotext returned.
    return 0


def _run_ocr(
    image_bytes: bytes,
    options: DocumentExtractionOptions,
    *,
    page: int | None = None,
    _preinspected: tuple[int, int, bool] | None = None,
) -> tuple[str, tuple[float, float, float, float] | None, str | None]:
    """Run configured fast OCR and optional opt-in DeepSeek-OCR 2 escalation."""
    if options.ocr_fn is not None:
        text, box = options.ocr_fn(image_bytes, options.ocr_languages)
        engine: str | None = "custom_ocr" if text.strip() else None
    else:
        text, box = run_tesseract_ocr(
            image_bytes,
            languages=options.ocr_languages,
            fallback_to_installed=options.ocr_fallback_to_installed,
            timeout_s=options.ocr_timeout_s,
            _preinspected=_preinspected,
        )
        engine = "tesseract" if text.strip() else None

    # Optional opt-in DeepSeek-OCR 2 stage when explicitly enabled or low-char trigger fires.
    if options.deepseek_stage is not None and (
        options.deepseek_ocr_enabled or len(text.strip()) < options.deepseek_low_char_threshold
    ):
        md = options.deepseek_stage.extract_markdown(image_bytes, page=page).strip()
        if md:
            return md, box, "deepseek-ocr-2"
    return text.strip(), box, engine


def extract_pdf_units(
    raw_bytes: bytes,
    *,
    options: DocumentExtractionOptions | None = None,
) -> list[ExtractedUnit]:
    """Extract per-page units from a PDF: born-digital directly, scanned pages via fast OCR.

    Raises ``RuntimeError`` (pypdfium2's ``PdfiumError`` or a poppler read error) when the
    installed backend cannot open the PDF, so the indexer records it as a failure.
    """
    opts = options or DocumentExtractionOptions()
    born_digital = _extract_pdf_born_digital_pages(raw_bytes)
    page_count = max(len(born_digital), _pdf_page_count(raw_bytes))
    units: list[ExtractedUnit] = []

    for idx in range(page_count):
        page_num = idx + 1
        text = born_digital[idx] if idx < len(born_digital) else ""
        char_count = len("".join(text.split()))
        ocr_used = False
        ocr_engine: str | None = None
        box: tuple[float, float, float, float] | None = None
        page_png: bytes | None = None

        if char_count < opts.min_pdf_page_chars and opts.enable_ocr:
            page_png = _render_pdf_page_png(raw_bytes, page_num, dpi=opts.pdf_render_dpi)
            if page_png is not None:
                ocr_text, box, ocr_engine = _run_ocr(page_png, opts, page=page_num)
                if ocr_text:
                    text = ocr_text
                    ocr_used = True
        elif opts.deepseek_ocr_enabled and opts.deepseek_stage is not None:
            page_png = _render_pdf_page_png(raw_bytes, page_num, dpi=opts.pdf_render_dpi)
            if page_png is not None:
                md = opts.deepseek_stage.extract_markdown(page_png, page=page_num).strip()
                if md:
                    text = md
                    ocr_used = True
                    ocr_engine = "deepseek-ocr-2"

        units.append(
            ExtractedUnit(
                unit_index=idx,
                kind="pdf",
                text=text,
                page=page_num,
                box=box,
                char_start=0,
                char_end=len(text),
                ocr_used=ocr_used,
                ocr_engine=ocr_engine,
                page_image_bytes=page_png,
            )
        )
    if units:
        return units
    if not pdf_backend_available():
        _warn_no_pdf_backend()
    # No page was read, usually because no backend is installed (both backends raise for a PDF
    # they cannot open, zero-page PDFs included): index the file by its name.
    return [ExtractedUnit(unit_index=0, kind="pdf", text="", char_start=0, char_end=0)]


def _warn_no_pdf_backend() -> None:
    global _WARNED_NO_PDF_BACKEND
    if _WARNED_NO_PDF_BACKEND:
        return
    _WARNED_NO_PDF_BACKEND = True
    logger.warning(
        "No PDF backend: install pypdfium2 or poppler (pdftotext, pdfinfo) to index PDF pages; "
        "until then PDFs are indexed by filename only"
    )


def extract_image_ocr_unit(
    image_bytes: bytes,
    *,
    options: DocumentExtractionOptions | None = None,
) -> ExtractedUnit:
    """Extract optional OCR text and normalized bounding box for a standalone image/screenshot."""
    opts = options or DocumentExtractionOptions()
    if not opts.enable_ocr:
        return ExtractedUnit(unit_index=0, kind="image", text="", char_start=0, char_end=0)
    preinspected: tuple[int, int, bool] | None = None
    if opts.ocr_fn is None:
        should_ocr, width, height, raw_safe = _inspect_image_for_ocr(image_bytes)
        if not should_ocr:
            return ExtractedUnit(unit_index=0, kind="image", text="", char_start=0, char_end=0)
        preinspected = (width, height, raw_safe)
    text, box, engine = _run_ocr(image_bytes, opts, page=None, _preinspected=preinspected)
    return ExtractedUnit(
        unit_index=0,
        kind="image",
        text=text,
        page=None,
        box=box,
        char_start=0,
        char_end=len(text),
        ocr_used=bool(text),
        ocr_engine=engine,
    )


def extract_document_units(
    path: Path,
    raw_bytes: bytes,
    *,
    options: DocumentExtractionOptions | None = None,
) -> list[ExtractedUnit]:
    """Extract searchable units with page numbers or exact character offsets for a document."""
    opts = options or DocumentExtractionOptions()
    suffix = path.suffix.lower()
    if suffix in PDF_EXTENSIONS:
        return extract_pdf_units(raw_bytes, options=opts)

    kind = "code" if suffix in CODE_EXTENSIONS else "document"
    if suffix == ".docx":
        full_text = extract_docx_text(raw_bytes)
    elif suffix == ".odt":
        full_text = extract_odt_text(raw_bytes)
    elif suffix in (".html", ".htm"):
        full_text = extract_html_text(raw_bytes.decode("utf-8", errors="replace"))
    elif suffix == ".rtf":
        full_text = extract_rtf_text(raw_bytes.decode("latin-1", errors="replace"))
    else:
        full_text = raw_bytes.decode("utf-8", errors="replace")

    chunks = chunk_text_with_offsets(
        full_text,
        max_chars=opts.max_chunk_chars,
        overlap_chars=opts.chunk_overlap_chars,
    )
    if not chunks:
        return [
            ExtractedUnit(
                unit_index=0,
                kind=kind,
                text="",
                char_start=0,
                char_end=0,
            )
        ]
    return [
        ExtractedUnit(
            unit_index=idx,
            kind=kind,
            text=chunk_text,
            char_start=start,
            char_end=end,
        )
        for idx, (start, end, chunk_text) in enumerate(chunks)
    ]
