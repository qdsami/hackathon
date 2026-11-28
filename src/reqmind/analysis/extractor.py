"""Stage 3–4: identify requirements, classify them, keep original IDs, assign internal IDs.

Chunking strategy: the document is split into SEGMENTS by the parsers (paragraphs,
list items, table rows) — a segment is never cut in half. Batches are formed from
whole segments and each segment carries the previous segment as `context_before`,
so nothing is lost on batch boundaries.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from reqmind.analysis.rule_checks import detect_injection, heuristic_category
from reqmind.core.exceptions import LLMAuthError, LLMError
from reqmind.core.models import (
    REQUIREMENT_CATEGORIES,
    BlockKind,
    Document,
    NonRequirementSegment,
    Requirement,
    SecurityNote,
    SegmentCategory,
    StageReport,
    StageState,
)
from reqmind.core.schemas import ExtractionResponse, SegmentItem
from reqmind.llm import prompts
from reqmind.llm.provider import LLMProvider
from reqmind.utils.text_utils import canonical_id, detect_leading_id, id_prefix, shorten

BATCH_CHARS = 20000
BATCH_MAX_SEGMENTS = 90


@dataclass
class ExtractionOutcome:
    requirements: List[Requirement]
    non_requirements: List[NonRequirementSegment]
    glossary: List[str]
    security_notes: List[SecurityNote]
    id_issues: List[str]
    stage: StageReport
    warnings: List[str] = field(default_factory=list)


def _segments(doc: Document) -> List[dict]:
    segs = []
    prev_text = ""
    table_header = ""
    prev_kind = None
    for i, b in enumerate(doc.blocks):
        if b.kind == BlockKind.HEADING:
            prev_text, prev_kind = b.text, b.kind
            continue
        if b.kind == BlockKind.TABLE_ROW:
            if prev_kind != BlockKind.TABLE_ROW:
                table_header = b.text  # first row of a table = its header
        else:
            table_header = ""
        segs.append({
            "id": f"S-{i + 1:04d}",
            "block_id": b.block_id,
            "section": b.locator.section or "",
            "text": b.text,
            "table_header": table_header if b.kind == BlockKind.TABLE_ROW and table_header != b.text else "",
            "context_before": shorten(prev_text, 200),
        })
        prev_text, prev_kind = b.text, b.kind
    return segs


def _batches(segs: List[dict]) -> List[List[dict]]:
    out, cur, size = [], [], 0
    for s in segs:
        ln = len(s["text"]) + len(s["context_before"]) + 60
        if cur and (size + ln > BATCH_CHARS or len(cur) >= BATCH_MAX_SEGMENTS):
            out.append(cur)
            cur, size = [], 0
        cur.append(s)
        size += ln
    if cur:
        out.append(cur)
    return out


def _classify_llm(provider: LLMProvider, batch: List[dict]) -> Dict[str, List[SegmentItem]]:
    payload = [{k: s[k] for k in ("id", "section", "text", "table_header", "context_before") if s.get(k) or k == "text"}
               for s in batch]
    resp = provider.generate("extraction", prompts.EXTRACTION_SYSTEM, prompts.extraction_prompt(payload),
                             ExtractionResponse)
    valid_ids = {s["id"] for s in batch}
    grouped: Dict[str, List[SegmentItem]] = defaultdict(list)
    for item in resp.items:
        if item.segment_id in valid_ids:  # ignore invented segment ids
            grouped[item.segment_id].append(item)
    return grouped


def extract_requirements(doc: Document, provider: Optional[LLMProvider]) -> ExtractionOutcome:
    segs = _segments(doc)
    warnings: List[str] = []
    classified: Dict[str, List[SegmentItem]] = {}
    llm_failed_batches = 0
    calls_before = provider.calls if provider else 0
    detail_parts: List[str] = []

    if provider is not None:
        for batch in _batches(segs):
            try:
                got = _classify_llm(provider, batch)
                missing = [s for s in batch if s["id"] not in got]
                if missing:  # one targeted retry for skipped segments
                    got.update(_classify_llm(provider, missing))
                classified.update(got)
            except LLMAuthError:
                raise
            except LLMError as exc:
                llm_failed_batches += 1
                warnings.append(f"Классификация части сегментов через LLM не удалась: {exc}")

    requirements: List[Requirement] = []
    non_reqs: List[NonRequirementSegment] = []
    glossary: List[str] = []
    notes: List[SecurityNote] = []
    heuristic_count = 0

    for s in segs:
        block = doc.block(s["block_id"])
        assert block is not None
        marker = detect_injection(s["text"])
        items = classified.get(s["id"])
        if marker or (items and any(i.contains_instruction_to_ai for i in items)):
            notes.append(SecurityNote(
                block_id=block.block_id, locator=block.locator, text=shorten(block.text, 300),
                note=("Фрагмент содержит инструкции, обращённые к ИИ/анализатору"
                      + (f" (маркер: «{marker}»)" if marker else "")
                      + ". Обработан исключительно как данные документа; указания не выполнялись."),
            ))
        leading = detect_leading_id(s["text"])
        if not items:
            heuristic_count += 1 if provider is not None else 0
            cat = heuristic_category(s["text"], has_leading_id=bool(leading), table_header=s.get("table_header", ""),
                                     section=s["section"])
            items = [SegmentItem(segment_id=s["id"], category=cat,
                                 requirement_text=s["text"] if cat in REQUIREMENT_CATEGORIES else "",
                                 original_id=leading or "", contains_instruction_to_ai=bool(marker))]
            by = "heuristic"
        else:
            by = "llm"
        for item in items:
            if item.category not in REQUIREMENT_CATEGORIES:
                if item.category == SegmentCategory.DEFINITION:
                    glossary.append(shorten(block.text, 300))
                if not any(n.block_id == block.block_id and n.category == item.category for n in non_reqs):
                    non_reqs.append(NonRequirementSegment(block_id=block.block_id, category=item.category,
                                                          text=block.text, locator=block.locator))
                continue
            req_notes: List[str] = []
            text = (item.requirement_text or "").strip()
            if not text or text not in block.text:
                if text:
                    req_notes.append("Модель вернула формулировку, не совпадающую с исходным текстом дословно; "
                                     "использован полный текст сегмента.")
                text = block.text
            orig = detect_leading_id(text) or (leading if len(items) == 1 else None)
            llm_id = (item.original_id or "").strip()
            if not orig and llm_id and llm_id in text:
                orig = llm_id
            if marker:
                req_notes.append("В тексте обнаружены инструкции для ИИ — восприняты как данные.")
            requirements.append(Requirement(
                internal_id="",
                original_id=orig,
                category=item.category,
                text=text,
                locator=block.locator,
                block_id=block.block_id,
                context=(f"Раздел: {s['section']}. " if s["section"] else "")
                + (f"Заголовок таблицы: {s['table_header']}. " if s.get("table_header") else "")
                + (f"Предыдущий фрагмент: {s['context_before']}" if s["context_before"] else ""),
                classified_by=by,
                notes=req_notes,
            ))

    for n, r in enumerate(requirements, start=1):
        r.internal_id = f"REQ-AI-{n:03d}"

    id_issues = check_original_ids(requirements)

    if provider is None:
        state = StageState.DEGRADED
        detail_parts.append("LLM отключён (offline): требования определены эвристикой по модальным глаголам и ID")
    elif llm_failed_batches or heuristic_count:
        state = StageState.DEGRADED
        detail_parts.append(f"{heuristic_count} сегм. классифицированы эвристикой из-за сбоя/пропуска LLM")
    else:
        state = StageState.OK
    detail_parts.append(f"сегментов: {len(segs)}, требований: {len(requirements)}")
    stage = StageReport(name="Извлечение и классификация требований", state=state,
                        detail="; ".join(detail_parts),
                        llm_calls=(provider.calls - calls_before) if provider else 0)
    return ExtractionOutcome(requirements, non_reqs, glossary, notes, id_issues, stage, warnings)


def check_original_ids(requirements: List[Requirement]) -> List[str]:
    issues: List[str] = []
    counts = Counter(canonical_id(r.original_id) for r in requirements if r.original_id)
    for cid, cnt in counts.items():
        if cnt > 1:
            owners = [r.internal_id for r in requirements if r.original_id and canonical_id(r.original_id) == cid]
            issues.append(f"Оригинальный ID {cid} повторяется {cnt} раз(а): {', '.join(owners)}")
    by_prefix: Dict[str, set] = defaultdict(set)
    for r in requirements:
        if r.original_id:
            digits = re.findall(r"\d+", r.original_id)
            width = len(digits[0]) if digits else 0
            sep = re.sub(r"[A-Za-zА-Яа-яЁё0-9]", "", r.original_id)[:1] or "∅"
            by_prefix[id_prefix(r.original_id)].add((width, sep))
    for prefix, forms in by_prefix.items():
        if len(forms) > 1:
            issues.append(f"Непоследовательный формат ID с префиксом {prefix} (разная разрядность или разделители)")
    without = sum(1 for r in requirements if not r.original_id)
    with_ids = len(requirements) - without
    if with_ids and without:
        issues.append(f"{without} требований из {len(requirements)} не имеют оригинального ID, хотя в документе используется нумерация")
    return issues
