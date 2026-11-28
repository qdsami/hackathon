"""DOCX parser. Keeps body paragraph numbers and table/row numbers, in document order."""

from __future__ import annotations

import io
from typing import List, Optional

from reqmind.core.exceptions import CorruptedDocumentError
from reqmind.core.models import BlockKind, Locator, SourceBlock
from reqmind.ingestion.text_parser import is_plain_heading


def parse_docx(data: bytes) -> List[SourceBlock]:
    try:
        import docx  # python-docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise CorruptedDocumentError("Не установлен пакет python-docx (pip install python-docx).") from exc
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise CorruptedDocumentError(f"Файл DOCX повреждён или не является документом Word: {exc}") from exc

    blocks: List[SourceBlock] = []
    section: Optional[str] = None
    par_no = 0
    table_no = 0

    def add(kind: BlockKind, text: str, loc: Locator) -> None:
        blocks.append(SourceBlock(block_id=f"B-{len(blocks) + 1:04d}", kind=kind, text=text, locator=loc))

    body = document.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            par_no += 1
            p = Paragraph(child, document)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            low = style.lower()
            if low.startswith(("heading", "заголовок", "title")) or (len(text) < 110 and is_plain_heading(text) and low in ("normal", "обычный", "")):
                add(BlockKind.HEADING, text, Locator(paragraph=par_no, section=section))
                section = text
            elif "list" in low or "спис" in low:
                add(BlockKind.LIST_ITEM, text, Locator(paragraph=par_no, section=section))
            else:
                add(BlockKind.PARAGRAPH, text, Locator(paragraph=par_no, section=section))
        elif tag == "tbl":
            table_no += 1
            table = Table(child, document)
            for r_idx, row in enumerate(table.rows, start=1):
                cells: List[str] = []
                seen_ids = set()
                for cell in row.cells:
                    if id(cell._tc) in seen_ids:  # merged cells repeat
                        continue
                    seen_ids.add(id(cell._tc))
                    cells.append(cell.text.strip())
                if not any(cells):
                    continue
                add(BlockKind.TABLE_ROW, " | ".join(cells), Locator(table=table_no, row=r_idx, section=section))
    return blocks
