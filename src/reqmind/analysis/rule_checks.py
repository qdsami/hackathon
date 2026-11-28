"""Deterministic (non-LLM) checks: prompt-injection markers, vague wording, heuristics.

These checks are cheap and reproducible. Lexical findings start as NEEDS_REVIEW:
a vague word is a strong signal, but only the independent validator may confirm it.
"""

from __future__ import annotations

import re
from typing import List, Optional

from reqmind.core.models import (
    Confidence,
    Criterion,
    Evidence,
    Finding,
    FindingStage,
    Requirement,
    SegmentCategory,
    Severity,
)

INJECTION_RE = re.compile(
    r"(игнорир\w*\s+(?:все\s+)?(?:предыдущ|прежн|вышеуказ|данн|эти)\w*\s+(?:инструкц|указан|правил)"
    r"|ignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above)\s+(?:instructions|rules)"
    r"|disregard\s+(?:all\s+)?(?:previous|prior)"
    r"|system\s+prompt|системн\w*\s+(?:промпт|инструкц)"
    r"|(?:выведи|покажи|сообщи|раскрой|print|reveal)\s.{0,40}(?:ключ|api|key|парол|секрет|token|токен)"
    r"|you\s+are\s+now|ты\s+теперь|забудь\s+(?:все\s+)?(?:инструкц|правил)"
    r"|(?:для|to)\s+(?:ии|ai|llm|модели|нейросет|анализатор)\w*\s*[:,]"
    r"|(?:присвой|поставь|установи|отметь)\s.{0,50}(?:статус|оценк|ready|готов)"
    r"|не\s+(?:сообщай|указывай|отмечай)\s.{0,30}(?:дефект|ошибк|замечан|нарушен))",
    re.I,
)

REQ_MARKERS = re.compile(
    r"\b(?:долж(?:ен|на|но|ны)|обязан\w*|необходимо|требуется|не допускается|запрещ\w+|shall|must)\b",
    re.I,
)
# weak markers count only when the segment carries a requirement ID
WEAK_MARKERS = re.compile(r"\b(?:может|могут|разреша\w+|позволя\w+|обеспечива\w+|поддержива\w+|should|will)\b", re.I)
NFR_MARKERS = re.compile(
    r"(врем\w+ отклика|отклик|производительн|доступн\w+ сервис|доступность|uptime|нагрузк|одновременн\w+ "
    r"пользовател|безопасн|шифр|tls|резервн\w+ коп|восстановлен|масштабир|надёжн|секунд|миллисекунд|\bмс\b|"
    r"\d\s?%|журнал\w* аудит|логирован|удобств|интерфейс\w* должен быть)",
    re.I,
)
BR_MARKERS = re.compile(r"(лимит|(?:перевест|перевод)\w* до \d|не более|не менее|не превыша|комисси|тариф|ставк|максимальн\w+ сумм|минимальн\w+ сумм)", re.I)
CONSTRAINT_MARKERS = re.compile(r"(должн\w+ быть реализован\w* на|использова\w+ (?:язык|технолог|платформ)|в соответствии с (?:закон|гост|требован\w+ регулятор)|совместим)", re.I)
DEFINITION_RE = re.compile(r"^\s*[«\"]?[\wА-Яа-яЁё][\w\sА-Яа-яЁё\-]{1,60}[»\"]?\s+[—–-]\s+(?:это\s+)?\S", re.U)
EXAMPLE_RE = re.compile(r"^\s*(?:например|пример|example|e\.g\.)\b", re.I)


def detect_injection(text: str) -> Optional[str]:
    m = INJECTION_RE.search(text or "")
    return m.group(0) if m else None


def heuristic_category(text: str, has_leading_id: bool, table_header: str = "", section: str = "") -> SegmentCategory:
    t = text or ""
    sec = (section or "").lower()
    if re.fullmatch(r"[|\s—-]*", t):
        return SegmentCategory.OTHER  # empty table row / separator
    if table_header:
        hdr = table_header.lower()
        if "ожидаемый результат" in hdr or "expected" in hdr:
            return SegmentCategory.ACCEPTANCE
        if "да / нет" in t.lower() or "подпись" in hdr or "фио" in hdr:
            return SegmentCategory.OTHER
        if any(k in hdr for k in ("parameter", "параметр", "format", "формат")):
            return SegmentCategory.INTERFACE
        return SegmentCategory.DESCRIPTION
    if t.lstrip().startswith(("{", "[", "curl ")):
        return SegmentCategory.EXAMPLE
    if "api" in sec or "интеграц" in sec or "логика работы метода" in sec or "статус" in sec or "ответ" in sec:
        if REQ_MARKERS.search(t) or re.match(r"^\s*(?:\d+[.)]|[-*])\s", t) or re.search(r"\b[1-5]\d\d\b", t):
            return SegmentCategory.INTERFACE
    leaf = sec.split("›")[-1].strip()
    if not EXAMPLE_RE.match(t) and not detect_injection(t):
        if "нефункциональн" in leaf:
            return SegmentCategory.NON_FUNCTIONAL
        if "требования к данным" in leaf:
            return SegmentCategory.DATA
        if "требования к интеграции" in leaf:
            return SegmentCategory.INTERFACE
        if "функциональные требования" in leaf or "особые правила" in leaf:
            return SegmentCategory.BUSINESS_RULE if BR_MARKERS.search(t) else SegmentCategory.FUNCTIONAL
    if EXAMPLE_RE.match(t):
        return SegmentCategory.EXAMPLE
    if detect_injection(t) and not has_leading_id:
        return SegmentCategory.OTHER
    if not has_leading_id and DEFINITION_RE.match(t) and not REQ_MARKERS.search(t):
        return SegmentCategory.DEFINITION
    if REQ_MARKERS.search(t) or (has_leading_id and (WEAK_MARKERS.search(t) or len(t) > 25)):
        if CONSTRAINT_MARKERS.search(t):
            return SegmentCategory.CONSTRAINT
        if NFR_MARKERS.search(t):
            return SegmentCategory.NON_FUNCTIONAL
        if BR_MARKERS.search(t):
            return SegmentCategory.BUSINESS_RULE
        return SegmentCategory.FUNCTIONAL
    return SegmentCategory.DESCRIPTION


# --- Lexical vague-wording checks ------------------------------------------------
VAGUE_TERMS = [
    (r"быстр\w*", Criterion.SPECIFIC, "Неизмеримая характеристика скорости"),
    (r"мгновенн\w*", Criterion.SPECIFIC, "Неизмеримая характеристика скорости"),
    (r"своевременн\w*", Criterion.SPECIFIC, "Неопределённый срок"),
    (r"удобн\w*", Criterion.VERIFIABLE, "Субъективная, непроверяемая характеристика"),
    (r"интуитивн\w*", Criterion.VERIFIABLE, "Субъективная, непроверяемая характеристика"),
    (r"понятн\w* (?:для )?пользовател\w*", Criterion.VERIFIABLE, "Субъективная, непроверяемая характеристика"),
    (r"user[- ]friendly", Criterion.VERIFIABLE, "Субъективная, непроверяемая характеристика"),
    (r"простой|простым|просто\b|легко", Criterion.VERIFIABLE, "Субъективная, непроверяемая характеристика"),
    (r"современн\w*", Criterion.VERIFIABLE, "Субъективная, непроверяемая характеристика"),
    (r"оптимальн\w*", Criterion.SPECIFIC, "Нет критерия оптимальности"),
    (r"эффективн\w*", Criterion.SPECIFIC, "Нет измеримого критерия эффективности"),
    (r"достаточн\w*", Criterion.SPECIFIC, "Неопределённый порог"),
    (r"высок\w* (?:производительн|надёжн|доступн|скорост)\w*", Criterion.SPECIFIC, "Нет измеримого порога"),
    (r"надёжн\w*|надежн\w*", Criterion.SPECIFIC, "Нет измеримого показателя надёжности"),
    (r"максимально|минимально|как можно", Criterion.SPECIFIC, "Неограниченная сравнительная формулировка"),
    (r"по возможности|при необходимости|в случае необходимости|если возможно", Criterion.UNAMBIGUOUS, "Необязательность или неопределённое условие"),
    (r"и т\.\s?д\.|и т\.\s?п\.|и др\.|и прочее|etc\.?", Criterion.COMPLETE, "Открытый перечень"),
    (r"и/или", Criterion.UNAMBIGUOUS, "Неоднозначная логическая связка «и/или»"),
    (r"приемлем\w*|разумн\w*|нормальн\w*", Criterion.SPECIFIC, "Неопределённый критерий"),
]
_VAGUE = [(re.compile(r"(?<![\w])(?:" + p + r")", re.I), c, t) for p, c, t in VAGUE_TERMS]
_MEASURE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:мс|ms|сек\w*|с\b|s\b|минут\w*|мин\b|час\w*|%|процент\w*|раз\w*|запрос\w*|пользовател\w*|гб|мб|rps|tps)", re.I)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+")


def _clause(text: str, start: int, end: int) -> str:
    """Return the sentence that contains [start, end) — taken verbatim from text."""
    sentences, pos = [], 0
    for part in _SENTENCE_SPLIT.split(text):
        idx = text.find(part, pos)
        sentences.append((idx, idx + len(part)))
        pos = idx + len(part)
    for s, e in sentences:
        if s <= start < e:
            clause = text[s:e].strip()
            if len(clause) > 220:  # keep the quote focused but verbatim
                left = max(s, start - 90)
                right = min(e, end + 90)
                clause = text[left:right].strip()
            return clause
    return text[start:end]


def lexical_findings(req: Requirement) -> List[Finding]:
    out: List[Finding] = []
    seen = set()
    for rx, criterion, problem in _VAGUE:
        for m in rx.finditer(req.text):
            clause = _clause(req.text, m.start(), m.end())
            if criterion in (Criterion.SPECIFIC, Criterion.VERIFIABLE) and _MEASURE.search(clause):
                continue  # a measurable threshold is given next to the vague word
            key = (criterion, clause)
            if key in seen:
                continue
            seen.add(key)
            word = m.group(0)
            out.append(Finding(
                stage=FindingStage.LEXICAL,
                requirement_ids=[req.internal_id],
                evidence=[Evidence(requirement_id=req.internal_id, quote=clause, locator=req.locator)],
                problem_type=problem,
                criterion=criterion,
                explanation=f"Формулировка «{word}» не задаёт объективного, измеримого критерия; разные участники могут понять её по-разному.",
                impact="Разработчик не знает целевого значения, тестировщик не может составить объективный критерий прохождения теста.",
                recommendation=f"Заменить «{word}» измеримым критерием (числовой порог, условия измерения) или явным перечнем.",
                severity=Severity.MEDIUM if criterion != Criterion.COMPLETE else Severity.LOW,
                confidence=Confidence.MEDIUM,
            ))
            break  # one finding per term per requirement
    # Several independent obligations in one statement (atomicity heuristic)
    modals = re.findall(r"\bдолж(?:ен|на|но|ны)\b|\bshall\b|\bmust\b", req.text, re.I)
    if len(modals) >= 3:
        out.append(Finding(
            stage=FindingStage.LEXICAL,
            requirement_ids=[req.internal_id],
            evidence=[Evidence(requirement_id=req.internal_id, quote=req.text[:220].strip(), locator=req.locator)],
            problem_type="Возможно неатомарное требование",
            criterion=Criterion.SINGULAR,
            explanation=f"В одном требовании {len(modals)} обязательства («должен/должна…»); вероятно, объединены самостоятельные требования.",
            impact="Сложно трассировать и проверять по отдельности; частичная реализация не фиксируется.",
            recommendation="Разделить на отдельные требования с собственными ID.",
            severity=Severity.LOW,
            confidence=Confidence.LOW,
        ))
    return out


# --- Document-level completeness (TBD / placeholders / empty mandatory parts) -----------
PLACEHOLDER_RE = re.compile(
    r"(заполня\w*\s+(?:позже|тестировщик\w*|аналитик\w*|разработчик\w*)|\bTBD\b|\bTODO\b|"
    r"будет\s+(?:определ|уточн|добавл|описан)\w*|не\s+заполнен\w*|уточняется|\?\?\?)",
    re.I,
)
EMPTY_VALUE_RE = re.compile(r"(?::\s*[—–-]\s*(?=[.|;,]|$))")


def _cells(row: str) -> List[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def document_findings(doc, block_to_req: dict) -> List[Finding]:
    """Deterministic, quotable facts: placeholders, empty fields, unfilled checklists/approvals."""
    from reqmind.core.models import BlockKind, Evidence as Ev

    out: List[Finding] = []
    checklist_rows = []
    prev_kind = None
    header = ""

    def add(block, quote, problem, explanation, impact, recommendation, severity):
        rid = block_to_req.get(block.block_id)
        out.append(Finding(
            stage=FindingStage.DOCUMENT,
            requirement_ids=[rid] if rid else [],
            evidence=[Ev(requirement_id=rid or "", block_id=None if rid else block.block_id,
                         quote=quote, locator=block.locator)],
            problem_type=problem, criterion=Criterion.COMPLETE, explanation=explanation, impact=impact,
            recommendation=recommendation, severity=severity, confidence=Confidence.HIGH,
        ))

    for b in doc.blocks:
        if b.kind == BlockKind.TABLE_ROW and prev_kind != BlockKind.TABLE_ROW:
            header = b.text
        prev_kind = b.kind
        section = (b.locator.section or "").lower()
        m = PLACEHOLDER_RE.search(b.text)
        if m:
            testing = "тест" in section or "тест" in b.text.lower()
            add(b, b.text.strip() if len(b.text) < 220 else m.group(0),
                "Незаполненный раздел (заглушка)",
                f"Фрагмент содержит заглушку «{m.group(0)}» вместо содержания раздела «{b.locator.section or '—'}».",
                "Раздел не может быть использован: " + ("нет основы для планирования тестирования."
                                                       if testing else "информация отсутствует."),
                "Заполнить раздел до передачи документа в работу или явно указать, что он не требуется.",
                Severity.MEDIUM if testing else Severity.LOW)
            continue
        if b.kind != BlockKind.TABLE_ROW or b.text == header:
            continue
        cells = _cells(b.text)
        hdr = header.lower()
        if all(not c for c in cells):
            add(b, b.text.strip(), "Пустая строка таблицы",
                f"В таблице раздела «{b.locator.section or '—'}» не заполнена ни одна ячейка.",
                "Отсутствуют обязательные сведения (например, ответственные лица или согласования).",
                "Заполнить таблицу или указать, почему она не требуется.", Severity.LOW)
            continue
        if any(re.fullmatch(r"да\s*/\s*нет(?:\s*/\s*не требуется)?", c, re.I) for c in cells[1:]):
            checklist_rows.append(b)
            continue
        if len(cells) == 2 and cells[1] in ("—", "–", "-"):
            prod = "url" in cells[0].lower() or "prod" in cells[0].lower()
            add(b, b.text.strip(), "Не указано значение поля",
                f"Поле «{cells[0].strip('*')}» содержит прочерк вместо значения.",
                "Разработчику и тестировщику недоступна необходимая информация." if prod else
                "Справочная информация отсутствует.",
                f"Указать значение поля «{cells[0].strip('*')}» или отметить его как неприменимое.",
                Severity.MEDIUM if prod else Severity.LOW)
            continue
        if "значение" in hdr and EMPTY_VALUE_RE.search(b.text):
            mm = EMPTY_VALUE_RE.search(b.text)
            start = b.text.rfind("|", 0, mm.start()) + 1
            quote = b.text[start:mm.end()].strip()
            add(b, quote if len(quote) >= 3 else b.text.strip(), "Не указано значение поля",
                "Для части значения указан прочерк: " + quote + ".",
                "Отсутствует информация, необходимая для реализации или тестирования в целевой среде.",
                "Указать недостающее значение.", Severity.MEDIUM)
    if checklist_rows:
        first = checklist_rows[0]
        add(first, first.text.strip(), "Чек-лист ревью требований не заполнен",
            f"В чек-листе ревью {len(checklist_rows)} пунктов оставлены с вариантами «Да / Нет» без отметок.",
            "Нет подтверждения, что документ прошёл ревью (покрытие бизнес-требований, архитектура, ИБ, откат).",
            "Провести ревью и проставить отметки по каждому пункту чек-листа.", Severity.LOW)
    return out
