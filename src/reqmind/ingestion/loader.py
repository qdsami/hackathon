"""Document loader: reads the file ONCE in read-only mode and dispatches to a parser.

The source file is never opened for writing. Its SHA-256 is recorded so the
pipeline can prove at the end that the file has not changed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from reqmind.core.exceptions import DocumentError, EmptyDocumentError, UnsupportedFormatError
from reqmind.core.models import Document
from reqmind.ingestion.docx_parser import parse_docx
from reqmind.ingestion.pdf_parser import parse_pdf
from reqmind.ingestion.text_parser import decode_text, parse_lines

SUPPORTED = {".pdf": "pdf", ".docx": "docx", ".txt": "txt", ".md": "md", ".markdown": "md"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_input(path_str: str) -> Path:
    path = Path(str(path_str).strip().strip('"').strip("'")).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.exists():
        raise DocumentError(f"Файл не найден: {path}")
    if path.is_dir():
        raise DocumentError(f"Указана папка, а не файл: {path}")
    return path


def load_document(path_str: str, ocr: bool = True) -> Document:
    path = resolve_input(path_str)
    ext = path.suffix.lower()
    if ext == ".doc":
        raise UnsupportedFormatError("Формат .doc (Word 97-2003) не поддерживается. Сохраните файл как .docx или PDF.")
    if ext not in SUPPORTED:
        raise UnsupportedFormatError(
            f"Неподдерживаемый формат «{ext or 'без расширения'}». Поддерживаются: PDF, DOCX, TXT, MD."
        )
    fmt = SUPPORTED[ext]
    data = path.read_bytes()  # read-only
    if not data.strip():
        raise EmptyDocumentError(f"Файл пустой: {path.name}")

    doc = Document(
        path=str(path),
        name=path.name,
        format=fmt,
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
    )
    if fmt == "pdf":
        blocks, pages, warnings = parse_pdf(data, ocr=ocr)
        doc.pages, doc.warnings = pages, warnings
        if not blocks:
            unreadable = doc.unreadable_pages
            if unreadable:
                raise EmptyDocumentError(
                    "В PDF нет извлекаемого текста (похоже на скан). Не прочитаны страницы: "
                    + ", ".join(map(str, unreadable))
                    + ". Установите Tesseract OCR (см. README) или передайте текстовую версию документа."
                )
            raise EmptyDocumentError("В PDF не найден текст.")
    elif fmt == "docx":
        blocks = parse_docx(data)
    else:
        blocks = parse_lines(decode_text(data), markdown=(fmt == "md"))
    if not any(b.text.strip() for b in blocks):
        raise EmptyDocumentError(f"В документе {path.name} не найден текст для анализа.")
    doc.blocks = blocks
    return doc
