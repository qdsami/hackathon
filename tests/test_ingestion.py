"""Tests 1–5, 18–20: loading formats, locators, empty/corrupted/scanned docs, Windows paths."""

from __future__ import annotations

import pytest

from conftest import SIMPLE_TEXT, make_docx, make_pdf, make_scanned_pdf
from reqmind.core.exceptions import CorruptedDocumentError, DocumentError, EmptyDocumentError, UnsupportedFormatError
from reqmind.core.models import BlockKind, SourceKind
from reqmind.ingestion.loader import load_document


def _find(doc, needle):
    return next(b for b in doc.blocks if needle in b.text)


# 1. PDF
def test_load_pdf_with_page_and_line(tmp_path):
    p = make_pdf(tmp_path / "srs.pdf", [
        ["1. Overview", "REQ-001: The system shall store every order."],
        ["REQ-002: Система должна отправлять уведомление оператору."],
    ])
    doc = load_document(str(p))
    assert doc.format == "pdf" and len(doc.pages) == 2
    b1 = _find(doc, "REQ-001")
    assert b1.locator.page == 1 and b1.locator.line_start == 2
    b2 = _find(doc, "REQ-002")
    assert b2.locator.page == 2 and "уведомление" in b2.text
    assert all(b.locator.source_kind == SourceKind.TEXT for b in doc.blocks)


# 2. DOCX
def test_load_docx_paragraphs_and_tables(tmp_path):
    doc = load_document(str(make_docx(tmp_path / "srs.docx")))
    b = _find(doc, "REQ-010")
    assert b.locator.paragraph == 3 and b.locator.section == "1. Требования"
    row = _find(doc, "REQ-011")
    assert row.kind == BlockKind.TABLE_ROW and row.locator.table == 1 and row.locator.row == 2
    assert row.text.startswith("REQ-011 | ")


# 3. TXT + MD
@pytest.mark.parametrize("ext", ["txt", "md"])
def test_load_txt_md_line_numbers(tmp_path, ext):
    p = tmp_path / f"srs.{ext}"
    p.write_text(SIMPLE_TEXT, encoding="utf-8")
    doc = load_document(str(p))
    b = _find(doc, "REQ-002")
    assert b.locator.line_start == 5
    assert doc.format == ext


def test_txt_cp1251(tmp_path):
    p = tmp_path / "srs.txt"
    p.write_bytes(SIMPLE_TEXT.encode("cp1251"))
    assert "заявку" in _find(load_document(str(p)), "REQ-001").text


# 4. Coordinates: multi-line paragraph keeps a line range and section
def test_md_multiline_range_and_section(demo_path):
    doc = load_document(str(demo_path))
    b = _find(doc, "Модуль позволяет")
    assert b.locator.line_start < b.locator.line_end
    assert _find(doc, "REQ-018").locator.section == "4. Бизнес-правила"


# 18. empty / corrupted
def test_empty_file(tmp_path):
    p = tmp_path / "empty.md"
    p.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(str(p))


def test_corrupted_docx_and_pdf(tmp_path):
    (tmp_path / "bad.docx").write_bytes(b"not a zip at all")
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.4 garbage garbage")
    with pytest.raises(CorruptedDocumentError):
        load_document(str(tmp_path / "bad.docx"))
    with pytest.raises((CorruptedDocumentError, EmptyDocumentError)):
        load_document(str(tmp_path / "bad.pdf"))


def test_unsupported_and_missing(tmp_path):
    (tmp_path / "a.xlsx").write_bytes(b"x")
    with pytest.raises(UnsupportedFormatError):
        load_document(str(tmp_path / "a.xlsx"))
    with pytest.raises(DocumentError):
        load_document(str(tmp_path / "nope.pdf"))


# 19. scanned PDF
def test_scanned_pdf_without_ocr_is_not_silent(tmp_path):
    p = make_scanned_pdf(tmp_path / "scan.pdf")
    with pytest.raises(EmptyDocumentError) as e:
        load_document(str(p), ocr=False)
    assert "1" in str(e.value) and "скан" in str(e.value)


def test_partially_scanned_pdf_reports_pages(tmp_path):
    p = make_scanned_pdf(tmp_path / "mixed.pdf", text_pages=[["REQ-001: Система должна хранить данные."]])
    doc = load_document(str(p), ocr=False)
    assert doc.unreadable_pages == [2]
    assert any("Страница 2" in w for w in doc.warnings)


# 20. Windows-style paths with spaces and Cyrillic
def test_path_with_spaces_and_cyrillic(tmp_path):
    folder = tmp_path / "Мои документы" / "ТЗ проекта"
    folder.mkdir(parents=True)
    p = folder / "Требования v1.md"
    p.write_text(SIMPLE_TEXT, encoding="utf-8")
    doc = load_document(f'"{p}"')  # quoted, as pasted from Explorer
    assert doc.name == "Требования v1.md"
    rel = load_document(str(p.relative_to(tmp_path)))
    assert rel.sha256 == doc.sha256
