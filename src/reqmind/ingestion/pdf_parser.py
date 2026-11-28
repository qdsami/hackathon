"""PDF parser on PyMuPDF. Keeps page and per-page line numbers.

Scanned pages (no extractable text) are detected. If OCR is enabled and Tesseract is
available, they are recognised and every resulting block is marked source_kind=OCR.
Otherwise the pages are reported as unreadable — never silently skipped.
"""

from __future__ import annotations

import io
import re
import shutil
from typing import List, Optional, Tuple

from reqmind.core.exceptions import CorruptedDocumentError
from reqmind.core.models import BlockKind, Locator, PageInfo, SourceBlock, SourceKind
from reqmind.ingestion.text_parser import LIST_ITEM, is_plain_heading, parse_lines
from reqmind.utils.text_utils import detect_leading_id

PAGE_NUMBER_LINE = re.compile(r"^\s*(?:стр\.?|страница|page|с\.)?\s*\d{1,4}(?:\s*(?:из|of|/)\s*\d{1,4})?\s*$", re.I)
MIN_TEXT_CHARS = 15


def clean_pdf_line(text: str) -> str:
    """PDF text quirks: NBSP/thin spaces -> space; soft hyphen inside a token -> '-',
    soft hyphen at the end of a line (hyphenation) is kept for later joining."""
    t = text.replace("\u00a0", " ").replace("\u2007", " ").replace("\u202f", " ").replace("\u2011", "-")
    t = re.sub(r"(?<=\w)\u00ad(?=\w)", "-", t)
    return t


def ocr_status() -> Tuple[bool, str]:
    """(available, human readable detail)."""
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return False, "пакет pytesseract не установлен (pip install pytesseract)"
    if shutil.which("tesseract") is None:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
        except Exception:  # noqa: BLE001
            return False, "программа Tesseract OCR не найдена в PATH"
    try:
        import pytesseract

        langs = set(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001
        langs = set()
    if "rus" not in langs:
        return True, "Tesseract найден, но русский языковой пакет (rus) не установлен — распознавание только eng"
    return True, "Tesseract найден (rus+eng)"


def _ocr_page(page, dpi: int = 300) -> str:
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=dpi)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    try:
        langs = set(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001
        langs = set()
    lang = "rus+eng" if "rus" in langs else "eng"
    return pytesseract.image_to_string(image, lang=lang)


def parse_pdf(data: bytes, ocr: bool = True) -> Tuple[List[SourceBlock], List[PageInfo], List[str]]:
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except ImportError:
        try:
            import fitz  # older PyMuPDF
        except ImportError as exc:  # pragma: no cover
            raise CorruptedDocumentError("Не установлен пакет PyMuPDF (pip install pymupdf).") from exc
    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:  # noqa: BLE001
        pass

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise CorruptedDocumentError(f"Файл PDF повреждён или не читается: {exc}") from exc
    if doc.needs_pass:
        raise CorruptedDocumentError("PDF защищён паролем — откройте его без пароля и сохраните копию.")

    blocks: List[SourceBlock] = []
    pages: List[PageInfo] = []
    warnings: List[str] = []
    section: Optional[str] = None
    ocr_ok, ocr_detail = ocr_status() if ocr else (False, "OCR отключён параметром --no-ocr")
    if ocr and ocr_ok and "rus" in ocr_detail and "не установлен" in ocr_detail:
        warnings.append(ocr_detail)

    def add(kind: BlockKind, text: str, loc: Locator) -> None:
        blocks.append(SourceBlock(block_id=f"B-{len(blocks) + 1:04d}", kind=kind, text=text, locator=loc))

    for page_index in range(doc.page_count):
        page = doc.load_page(page_index)
        page_no = page_index + 1
        raw_text = page.get_text("text") or ""
        if len(raw_text.strip()) < MIN_TEXT_CHARS:
            has_images = bool(page.get_images(full=False))
            if not has_images and not raw_text.strip():
                pages.append(PageInfo(number=page_no, source_kind=SourceKind.TEXT, chars=0))
                continue  # genuinely blank page
            if ocr_ok:
                try:
                    text = _ocr_page(page)
                except Exception as exc:  # noqa: BLE001
                    text = ""
                    warnings.append(f"Страница {page_no}: ошибка OCR ({exc}).")
                if len(text.strip()) >= MIN_TEXT_CHARS:
                    for b in parse_lines(text, markdown=False, id_prefix="TMP"):
                        b.locator.page = page_no
                        b.locator.source_kind = SourceKind.OCR
                        b.locator.section = b.locator.section or section
                        if b.kind == BlockKind.HEADING:
                            section = b.text
                        add(b.kind, b.text, b.locator)
                    pages.append(PageInfo(number=page_no, source_kind=SourceKind.OCR, chars=len(text)))
                    continue
            pages.append(PageInfo(number=page_no, source_kind=None, chars=0))
            warnings.append(
                f"Страница {page_no}: текст не извлекается (вероятно, скан)."
                + ("" if ocr_ok else f" OCR недоступен: {ocr_detail}.")
            )
            continue

        # --- regular text extraction with line numbers ---------------------
        page_dict = page.get_text("dict", sort=True)
        lines: List[Tuple[int, int, str]] = []  # (line_no, block_idx, text)
        line_no = 0
        for b_idx, blk in enumerate(page_dict.get("blocks", [])):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                text = clean_pdf_line("".join(sp.get("text", "") for sp in ln.get("spans", []))).rstrip()
                if not text.strip():
                    continue
                line_no += 1
                if PAGE_NUMBER_LINE.match(text):
                    continue
                lines.append((line_no, b_idx, text))

        group: List[Tuple[int, int, str]] = []

        def flush() -> None:
            nonlocal group, section
            if not group:
                return
            body = "\n".join(t.strip() for _, _, t in group).strip()
            loc = Locator(page=page_no, line_start=group[0][0], line_end=group[-1][0], section=section)
            if len(group) == 1 and is_plain_heading(body):
                add(BlockKind.HEADING, body, loc)
                section = body
            elif LIST_ITEM.match(group[0][2]):
                add(BlockKind.LIST_ITEM, body, loc)
            else:
                add(BlockKind.PARAGRAPH, body, loc)
            group = []

        prev_block = None
        for ln_no, b_idx, text in lines:
            new_unit = (
                prev_block is not None and b_idx != prev_block
            ) or LIST_ITEM.match(text) or detect_leading_id(text) or (is_plain_heading(text) and not group)
            if new_unit:
                flush()
            if is_plain_heading(text) and not group and b_idx != prev_block:
                group = [(ln_no, b_idx, text)]
                flush()
                prev_block = b_idx
                continue
            group.append((ln_no, b_idx, text))
            prev_block = b_idx
        flush()
        pages.append(PageInfo(number=page_no, source_kind=SourceKind.TEXT, chars=len(raw_text)))
    doc.close()
    return blocks, pages, warnings
