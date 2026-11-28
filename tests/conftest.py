from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEMO = ROOT / "examples" / "demo_requirements.md"

SIMPLE_TEXT = """1. Общие положения
Документ описывает систему учёта заявок.

REQ-001: Система должна сохранять заявку пользователя в базе данных.
REQ-002: Система должна отправлять уведомление оператору при создании заявки.
"""


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """No real API key, no real .env from the developer machine."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setenv("REQMIND_ENV_FILE", str(tmp_path / "no.env"))  # never read the real .env with a key
    monkeypatch.setenv("REQMIND_UI_REPORTS_DIR", str(tmp_path / "ui_reports"))
    monkeypatch.chdir(tmp_path)
    yield


@pytest.fixture
def demo_path() -> Path:
    return DEMO


def make_pdf(path: Path, pages):
    import pymupdf as fitz

    doc = fitz.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for line in lines:
            _put(page, (72, y), line)
            y += 18
    doc.save(str(path))
    doc.close()
    return path


def _put(page, point, line):
    font = _cyrillic_font()
    if font:
        page.insert_text(point, line, fontname="cyr", fontfile=font, fontsize=11)
    else:
        page.insert_text(point, line, fontname="helv", fontsize=11)


def _cyrillic_font():
    """A TTF with Cyrillic glyphs (Windows ships Arial; Linux usually DejaVu)."""
    for cand in (r"C:\Windows\Fonts\arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial.ttf"):
        if Path(cand).exists():
            return cand
    return None


def make_scanned_pdf(path: Path, text_pages=()):
    """PDF whose (last) page is an image only — like a scan."""
    import pymupdf as fitz

    doc = fitz.open()
    for lines in text_pages:
        page = doc.new_page()
        y = 72
        for line in lines:
            _put(page, (72, y), line)
            y += 18
    page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 300, 120), 0)
    pix.clear_with(180)
    page.insert_image(fitz.Rect(72, 72, 372, 192), pixmap=pix)
    doc.save(str(path))
    doc.close()
    return path


def make_docx(path: Path):
    import docx

    d = docx.Document()
    d.add_heading("1. Требования", level=1)
    d.add_paragraph("Вводный абзац без требований.")
    d.add_paragraph("REQ-010: Система должна экспортировать отчёт в формате XLSX.")
    t = d.add_table(rows=3, cols=2)
    t.rows[0].cells[0].text, t.rows[0].cells[1].text = "ID", "Требование"
    t.rows[1].cells[0].text, t.rows[1].cells[1].text = "REQ-011", "Система должна хранить журнал входов 90 дней."
    t.rows[2].cells[0].text, t.rows[2].cells[1].text = "REQ-012", "Система должна блокировать учётную запись после 5 ошибок."
    d.save(str(path))
    return path
