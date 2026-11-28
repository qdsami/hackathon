"""TXT / Markdown parser. Keeps 1-based line numbers for every block."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from reqmind.core.exceptions import CorruptedDocumentError
from reqmind.core.models import BlockKind, Locator, SourceBlock
from reqmind.utils.text_utils import detect_leading_id

MD_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
NUMBERED_HEADING = re.compile(r"^\s*(\d+(?:\.\d+){0,4})\.?\s+([^\s].{0,100})$")
LIST_ITEM = re.compile(r"^\s*(?:[-*+•]|\d+[.)]|[a-zа-я][.)])\s+\S")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
HRULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
MODAL = re.compile(r"\b(долж|обязан|необходимо|требуется|shall|must|should|может|могут|разрешает|запрещ)", re.I)


def decode_text(data: bytes) -> str:
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16")
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise CorruptedDocumentError("Не удалось определить кодировку текстового файла (ожидается UTF-8 или Windows-1251).")


def is_plain_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 110:
        return False
    if s.endswith((".", ";", ":", ",")) and not NUMBERED_HEADING.match(s):
        return False
    m = NUMBERED_HEADING.match(s)
    if m and not MODAL.search(m.group(2)) and not m.group(2).rstrip().endswith((".", ";")):
        return True
    letters = re.sub(r"[^A-Za-zА-Яа-яЁё]", "", s)
    return len(letters) >= 4 and letters.isupper() and not MODAL.search(s)


def parse_lines(text: str, markdown: bool, id_prefix: str = "B") -> List[SourceBlock]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: List[SourceBlock] = []
    section: Optional[str] = None
    stack: List[Tuple[int, str]] = []  # (level, title) — Markdown heading path
    cur: Optional[Tuple[BlockKind, int, List[str]]] = None  # kind, start line, lines
    in_fence = False

    def flush(end_line: int) -> None:
        nonlocal cur
        if cur is None:
            return
        kind, start, buf = cur
        body = "\n".join(buf).strip()
        if body:
            blocks.append(SourceBlock(
                block_id=f"{id_prefix}-{len(blocks) + 1:04d}",
                kind=kind,
                text=body,
                locator=Locator(line_start=start, line_end=end_line, section=section),
            ))
        cur = None

    for no, raw in enumerate(lines, start=1):
        line = raw.rstrip()
        stripped = line.strip()
        if markdown and stripped.startswith("```"):
            in_fence = not in_fence
            flush(no - 1)
            continue
        if not stripped or (not in_fence and HRULE.match(line)):
            flush(no - 1)
            continue
        if in_fence:
            if cur is None:
                cur = (BlockKind.PARAGRAPH, no, [])
            cur[2].append(line)
            continue
        mh = MD_HEADING.match(line) if markdown else None
        if mh or (not markdown and cur is None and is_plain_heading(line)):
            flush(no - 1)
            title = mh.group(2).strip() if mh else stripped
            blocks.append(SourceBlock(
                block_id=f"{id_prefix}-{len(blocks) + 1:04d}",
                kind=BlockKind.HEADING,
                text=title if mh else stripped,
                locator=Locator(line_start=no, line_end=no, section=section),
            ))
            if mh:
                level = len(mh.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                # keep the path short: top-level document title is omitted when deeper levels exist
                path = [t for _, t in stack[1:]] if len(stack) > 1 else [t for _, t in stack]
                section = " › ".join(path[-3:])
            else:
                section = title
            continue
        if TABLE_ROW.match(line):
            flush(no - 1)
            if TABLE_SEP.match(line):
                continue
            blocks.append(SourceBlock(
                block_id=f"{id_prefix}-{len(blocks) + 1:04d}",
                kind=BlockKind.TABLE_ROW,
                text=stripped,
                locator=Locator(line_start=no, line_end=no, section=section),
            ))
            continue
        starts_new = bool(LIST_ITEM.match(line)) or bool(detect_leading_id(line))
        if starts_new:
            flush(no - 1)
            kind = BlockKind.LIST_ITEM if LIST_ITEM.match(line) else BlockKind.PARAGRAPH
            cur = (kind, no, [line.strip()])
            continue
        if cur is None:
            cur = (BlockKind.PARAGRAPH, no, [stripped])
        else:
            cur[2].append(stripped)
    flush(len(lines))
    return blocks
