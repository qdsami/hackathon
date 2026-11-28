"""Stage 9–10: independent Evidence Validation.

Two layers:
 1. Programmatic checks (no LLM, cannot be talked into anything): required fields,
    requirement IDs exist, quote really exists in the requirement / document,
    locator exists, both sides quoted for contradictions, duplicates.
 2. Independent LLM validator (separate prompt, sees only the finding and the
    source text) answers the six questions of the methodology.

Final status = the strictest of both layers. Only CONFIRMED is counted as a defect.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from reqmind.core.exceptions import LLMAuthError, LLMError
from reqmind.core.models import (
    EVIDENCE_ORDER,
    SEVERITY_ORDER,
    Confidence,
    CrossKind,
    Document,
    EvidenceStatus,
    Finding,
    FindingStage,
    Requirement,
    StageReport,
    StageState,
    ValidationCheck,
)
from reqmind.core.schemas import ValidationResponse
from reqmind.llm import prompts
from reqmind.llm.provider import LLMProvider
from reqmind.utils.text_utils import canonical_id, find_references, match_quote, normalize, strip_quote_marks

BATCH_SIZE = 12
DETERMINISTIC = {FindingStage.STRUCTURE, FindingStage.DOCUMENT}
TWO_SIDED = {CrossKind.CONTRADICTION, CrossKind.NUMERIC_CONFLICT, CrossKind.BUSINESS_RULE_INCONSISTENCY,
             CrossKind.DUPLICATE, CrossKind.LOGIC_INCONSISTENCY}


@dataclass
class ValidationOutcome:
    findings: List[Finding]
    stage: StageReport


def _worst(a: EvidenceStatus, b: EvidenceStatus) -> EvidenceStatus:
    return a if EVIDENCE_ORDER[a] >= EVIDENCE_ORDER[b] else b


def programmatic_checks(f: Finding, reqs: Dict[str, Requirement], doc: Document) -> EvidenceStatus:
    """Fill f.checks; return the best status the finding can still reach."""
    checks: List[ValidationCheck] = []
    cap = EvidenceStatus.CONFIRMED

    missing = [n for n, v in (("тип проблемы", f.problem_type), ("объяснение", f.explanation),
                              ("влияние", f.impact), ("рекомендация", f.recommendation)) if not (v or "").strip()]
    has_anchor = bool(f.requirement_ids) or any(ev.block_id for ev in f.evidence)
    ok = not missing and has_anchor and bool(f.evidence)
    checks.append(ValidationCheck(name="Обязательные поля заполнены", passed=ok,
                                  detail=("не заполнено: " + ", ".join(missing)) if missing else ""))
    if not ok:
        cap = EvidenceStatus.REJECTED

    unknown = [i for i in f.requirement_ids if i not in reqs]
    checks.append(ValidationCheck(name="ID требований существуют", passed=not unknown,
                                  detail=", ".join(unknown)))
    if unknown:
        cap = EvidenceStatus.REJECTED

    full_text = doc.full_text()
    quoted_reqs = set()
    quoted_blocks = set()
    for ev in f.evidence:
        if ev.block_id and not ev.requirement_id:  # quote from a non-requirement fragment of the document
            block = doc.block(ev.block_id)
            if block is None:
                ev.quote_found, ev.match_kind = False, "none"
                checks.append(ValidationCheck(name=f"Фрагмент {ev.block_id} существует", passed=False))
                cap = EvidenceStatus.REJECTED
                continue
            ev.quote = strip_quote_marks(ev.quote)
            ev.locator = ev.locator or block.locator
            kind = match_quote(ev.quote, block.text)
            ev.match_kind, ev.quote_found = kind, kind in ("exact", "normalized")
            checks.append(ValidationCheck(name=f"Цитата найдена во фрагменте документа ({block.locator.human()})",
                                          passed=bool(ev.quote_found), detail=f"совпадение: {kind}"))
            if ev.quote_found:
                quoted_blocks.add(ev.block_id)
            else:
                cap = _worst(cap, EvidenceStatus.NEEDS_REVIEW if kind == "fuzzy" else EvidenceStatus.REJECTED)
            continue
        req = reqs.get(ev.requirement_id)
        if req is None or ev.requirement_id not in f.requirement_ids:
            ev.quote_found, ev.match_kind = False, "none"
            checks.append(ValidationCheck(name="Цитата относится к требованию замечания", passed=False,
                                          detail=f"{ev.requirement_id} не входит в замечание"))
            cap = EvidenceStatus.REJECTED
            continue
        ev.quote = strip_quote_marks(ev.quote)
        ev.locator = ev.locator or req.locator
        in_req = match_quote(ev.quote, req.text)
        in_doc = match_quote(ev.quote, full_text) if in_req == "none" else in_req
        ev.match_kind = in_req
        ev.quote_found = in_req in ("exact", "normalized")
        if ev.quote_found:
            quoted_reqs.add(ev.requirement_id)
            checks.append(ValidationCheck(name=f"Цитата найдена в тексте {ev.requirement_id}", passed=True,
                                          detail=f"совпадение: {in_req}"))
        elif in_req == "fuzzy":
            checks.append(ValidationCheck(name=f"Цитата найдена в тексте {ev.requirement_id}", passed=False,
                                          detail="только приблизительное совпадение — цитата не дословная"))
            cap = _worst(cap, EvidenceStatus.NEEDS_REVIEW)
        else:
            where = "есть в документе, но не в тексте этого требования" if in_doc in ("exact", "normalized") \
                else "в документе не найдена"
            checks.append(ValidationCheck(name=f"Цитата найдена в тексте {ev.requirement_id}", passed=False,
                                          detail=where))
            cap = EvidenceStatus.REJECTED
        # locator sanity
        loc_ok = doc.block(req.block_id) is not None and (
            req.locator.page is None or 1 <= req.locator.page <= max(len(doc.pages), 1))
        if not loc_ok:
            checks.append(ValidationCheck(name="Расположение существует", passed=False))
            cap = EvidenceStatus.REJECTED

    sides = len(f.requirement_ids) + len({e.block_id for e in f.evidence if e.block_id and not e.requirement_id})
    if f.cross_kind in TWO_SIDED or (f.stage == FindingStage.CROSS and sides > 1):
        both = all(i in quoted_reqs for i in f.requirement_ids) and len(quoted_reqs) + len(quoted_blocks) >= 2
        checks.append(ValidationCheck(name="Цитаты приведены для каждой из сторон", passed=both))
        if not both:
            cap = EvidenceStatus.REJECTED if sides < 2 else _worst(cap, EvidenceStatus.NEEDS_REVIEW)

    claim = " ".join((f.problem_type, f.explanation, f.recommendation))
    about_ids = re.search(r"идентификатор|\bID\b|префикс", claim, re.I)
    if (about_ids and re.search(r"REQ-AI-\d+", claim)) or re.search(
            r"(?:системн|внутренн)\w*\s+(?:id|идентификатор)", claim, re.I):
        checks.append(ValidationCheck(name="Замечание не касается служебных ID ReqMind AI", passed=False,
                                      detail="внутренние ID REQ-AI-xxx не являются частью документа"))
        cap = EvidenceStatus.REJECTED

    if any(reqs[i].locator.source_kind.value == "ocr" for i in f.requirement_ids if i in reqs):
        checks.append(ValidationCheck(name="Текст получен без OCR", passed=False,
                                      detail="текст распознан OCR — возможны ошибки распознавания"))
        cap = _worst(cap, EvidenceStatus.NEEDS_REVIEW)

    f.checks = checks
    return cap


def _dup_key(f: Finding) -> Tuple:
    quotes = tuple(sorted(normalize(e.quote)[:80] for e in f.evidence))
    return (tuple(sorted(f.requirement_ids)), f.cross_kind.value if f.cross_kind else f.criterion.value, quotes)


def _other_requirements(f: Finding, reqs: Dict[str, Requirement]) -> set:
    """Requirements the finding's reasoning involves but is not attached to
    (e.g. a scenario on Ф-4 that conflicts with Ф-3) — such a finding is about an interaction."""
    text = " ".join((f.problem_type, f.explanation, f.context_analysis))
    own = set(f.requirement_ids)
    others = {i for i in re.findall(r"REQ-AI-\d{3}", text) if i in reqs} - own
    known = {canonical_id(r.original_id): r.internal_id for r in reqs.values() if r.original_id}
    for ref in find_references(text):
        rid = known.get(canonical_id(ref))
        if rid and rid not in own:
            others.add(rid)
    return others


def _mentions_other_requirement(f: Finding, reqs: Dict[str, Requirement]) -> bool:
    return bool(_other_requirements(f, reqs))


def _overlaps(a: Finding, b: Finding, reqs: Optional[Dict[str, Requirement]] = None) -> bool:
    if sorted(a.requirement_ids) != sorted(b.requirement_ids):
        return False
    same_kind = (a.cross_kind and a.cross_kind == b.cross_kind) or (a.criterion == b.criterion)
    # lexical hits and adversarial scenarios are secondary signals: when they point at the same
    # fragment as a primary finding, they are the same problem even if labelled with another criterion —
    # unless one of them is about an interaction with another requirement (then it is a different problem)
    secondary = {FindingStage.LEXICAL, FindingStage.ADVERSARIAL}
    if not same_kind:
        if (a.stage in secondary) == (b.stage in secondary):
            return False
        if reqs is not None and (_mentions_other_requirement(a, reqs) or _mentions_other_requirement(b, reqs)):
            return False
    qa = [normalize(e.quote) for e in a.evidence]
    qb = [normalize(e.quote) for e in b.evidence]
    return any(x and y and (x in y or y in x) for x in qa for y in qb)


STAGE_PRIORITY = {FindingStage.DOCUMENT: 0, FindingStage.STRUCTURE: 0, FindingStage.CROSS: 1, FindingStage.INDIVIDUAL: 2,
                  FindingStage.ADVERSARIAL: 3, FindingStage.LEXICAL: 4}


def deduplicate(findings: List[Finding], reqs: Optional[Dict[str, Requirement]] = None) -> None:
    """Mark later duplicates as REJECTED (kept in JSON for transparency)."""
    ordered = sorted(range(len(findings)), key=lambda i: (STAGE_PRIORITY[findings[i].stage], i))
    kept: List[Finding] = []
    for i in ordered:
        f = findings[i]
        if f.evidence_status == EvidenceStatus.REJECTED:
            continue
        dup = next((k for k in kept if _dup_key(k) == _dup_key(f) or _overlaps(k, f, reqs)), None)
        if dup is None and reqs is not None and f.stage in (FindingStage.ADVERSARIAL, FindingStage.LEXICAL):
            # a scenario about the interaction of X and Y is covered by a set-level finding on {X, Y}
            involved = set(f.requirement_ids) | _other_requirements(f, reqs)
            if len(involved) > 1:
                dup = next((k for k in kept if k.stage == FindingStage.CROSS and involved <= set(k.requirement_ids)),
                           None)
        if dup is not None:
            f.evidence_status = EvidenceStatus.REJECTED
            f.duplicate_of = dup.draft_key
            f.validation_notes.append(f"Дубликат замечания {dup.draft_key} — удалён из итогов.")
            # a lexical hit that the LLM also found strengthens the original
            if f.stage == FindingStage.LEXICAL and dup.stage == FindingStage.INDIVIDUAL:
                dup.validation_notes.append("Подтверждено также программной лексической проверкой.")
        else:
            kept.append(f)


def _payload(f: Finding, reqs: Dict[str, Requirement], doc: Document) -> dict:
    fragments = []
    for e in f.evidence:
        if e.block_id and not e.requirement_id:
            b = doc.block(e.block_id)
            if b is not None:
                fragments.append({"id": b.block_id, "section": b.locator.section or "", "text": b.text})
    return {
        "document_fragments": fragments,
        "finding_id": f.draft_key,
        "stage": f.stage.value,
        "problem_type": f.problem_type,
        "criterion": f.criterion.value,
        "claimed_severity": f.severity.value,
        "explanation": f.explanation,
        "context_analysis": f.context_analysis,
        "requirements": [{"id": i, "original_id": reqs[i].original_id or "", "text": reqs[i].text,
                          "context": reqs[i].context[:300]} for i in f.requirement_ids if i in reqs],
        "quotes": [{"requirement_id": e.requirement_id or e.block_id, "quote": e.quote} for e in f.evidence],
    }


def validate_findings(findings: List[Finding], requirements: List[Requirement], doc: Document,
                      provider: Optional[LLMProvider]) -> ValidationOutcome:
    reqs = {r.internal_id: r for r in requirements}
    for n, f in enumerate(findings, start=1):
        if not f.draft_key:
            f.draft_key = f"D-{n:03d}"
    caps: Dict[str, EvidenceStatus] = {}
    for f in findings:
        caps[f.draft_key] = programmatic_checks(f, reqs, doc)
        if caps[f.draft_key] == EvidenceStatus.REJECTED:
            f.evidence_status = EvidenceStatus.REJECTED
            f.validation_notes.append("Отклонено программной проверкой доказательства.")
        else:
            f.evidence_status = EvidenceStatus.NEEDS_REVIEW  # provisional
    deduplicate(findings, reqs)

    to_check = [f for f in findings if f.evidence_status != EvidenceStatus.REJECTED]
    # deterministic findings first: when the validator reports a duplicate, the programmatic one is kept
    to_check.sort(key=lambda f: STAGE_PRIORITY[f.stage])
    llm_verdicts: Dict[str, object] = {}
    failed_batches, errors = 0, []
    calls_before = provider.calls if provider else 0
    digest = prompts.digest(requirements)
    if provider is not None:
        for i in range(0, len(to_check), BATCH_SIZE):
            batch = to_check[i:i + BATCH_SIZE]
            try:
                resp = provider.generate("validation", prompts.VALIDATION_SYSTEM,
                                         prompts.validation_prompt([_payload(f, reqs, doc) for f in batch],
                                                                   digest),
                                         ValidationResponse)
            except LLMAuthError:
                raise
            except LLMError as exc:
                failed_batches += 1
                errors.append(str(exc))
                continue
            keys = {f.draft_key for f in batch}
            for item in resp.items:
                if item.finding_id in keys and item.finding_id not in llm_verdicts:
                    llm_verdicts[item.finding_id] = item

    by_key = {f.draft_key: f for f in findings}
    for f in to_check:
        cap = caps[f.draft_key]
        item = llm_verdicts.get(f.draft_key)
        if item is None:
            if f.stage in DETERMINISTIC and cap == EvidenceStatus.CONFIRMED:
                f.evidence_status = EvidenceStatus.CONFIRMED
                f.validation_notes.append("Подтверждено программно: факт установлен по тексту и ID без интерпретации.")
            else:
                f.evidence_status = EvidenceStatus.NEEDS_REVIEW
                f.validation_notes.append(
                    "Независимая LLM-проверка не выполнялась" + (" (offline-режим)" if provider is None else
                                                                   " (сбой или пропуск ответа модели)")
                    + " — требуется ручная проверка.")
            _soften_confidence(f)
            continue
        verdict = item.verdict  # type: ignore[attr-defined]
        if not item.quote_relates_to_requirement:  # type: ignore[attr-defined]
            verdict = EvidenceStatus.REJECTED
        if not item.quote_supports_violation:  # type: ignore[attr-defined]
            verdict = _worst(verdict, EvidenceStatus.NEEDS_REVIEW)
        if item.is_speculation or not item.context_preserved:  # type: ignore[attr-defined]
            verdict = _worst(verdict, EvidenceStatus.NEEDS_REVIEW)
        if f.stage in DETERMINISTIC and cap == EvidenceStatus.CONFIRMED and verdict != EvidenceStatus.REJECTED:
            verdict = EvidenceStatus.CONFIRMED  # deterministic facts (missing ID, duplicate ID) stand
        final = _worst(verdict, cap)
        dup = getattr(item, "duplicate_of", "")
        if dup and dup in by_key and dup != f.draft_key and by_key[dup].evidence_status != EvidenceStatus.REJECTED \
                and by_key[dup] in to_check and to_check.index(by_key[dup]) < to_check.index(f):
            final = EvidenceStatus.REJECTED
            f.duplicate_of = dup
            f.validation_notes.append(f"Валидатор: дубликат {dup}.")
        f.evidence_status = final
        adj = item.adjusted_severity  # type: ignore[attr-defined]
        if SEVERITY_ORDER[adj] > SEVERITY_ORDER[f.severity]:  # validator may only lower severity
            f.validation_notes.append(f"Серьёзность снижена валидатором: {f.severity.value} → {adj.value}.")
            f.severity = adj
        f.validation_notes.append(f"Независимый валидатор: {item.reasoning}")  # type: ignore[attr-defined]
        _soften_confidence(f)

    if provider is None:
        state, detail = StageState.DEGRADED, "только программные проверки (offline)"
    elif to_check and failed_batches * BATCH_SIZE >= len(to_check):
        state, detail = StageState.FAILED, "; ".join(errors)[:400]
    elif failed_batches:
        state, detail = StageState.DEGRADED, f"часть замечаний без LLM-валидации: {'; '.join(errors)[:300]}"
    else:
        state, detail = StageState.OK, ""
    counts = {s: sum(1 for f in findings if f.evidence_status == s) for s in EvidenceStatus}
    detail = (detail + "; " if detail else "") + ", ".join(f"{k.value}: {v}" for k, v in counts.items())
    return ValidationOutcome(findings, StageReport(name="Evidence Validation", state=state, detail=detail,
                                                   llm_calls=(provider.calls - calls_before) if provider else 0))


def _soften_confidence(f: Finding) -> None:
    if f.evidence_status == EvidenceStatus.NEEDS_REVIEW and f.confidence == Confidence.HIGH:
        f.confidence = Confidence.MEDIUM
    if f.evidence_status == EvidenceStatus.REJECTED:
        f.confidence = Confidence.LOW

