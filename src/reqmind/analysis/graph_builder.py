"""Stages 6–7: ReqGraph — relations between requirements and set-level problems.

Deterministic part (always runs, no LLM):
  * explicit references between requirements (REQ-005 mentions REQ-002),
  * references to IDs that do not exist in the document,
  * duplicated original IDs,
  * exact duplicates (same wording),
  * candidate pairs: shared vocabulary + different numbers (possible numeric conflicts)
    and near-duplicates. Candidates are NOT declared defects automatically.
LLM part: contradictions, duplicates, dependency/term problems with an explicit
context comparison (same_context). Pairs in different contexts are recorded as
"reviewed non-conflicts" and never become findings.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Optional, Set

import networkx as nx

from reqmind.core.exceptions import LLMAuthError, LLMError
from reqmind.core.models import (
    CROSS_KIND_CRITERION,
    CROSS_KIND_RU,
    SEVERITY_ORDER,
    BlockKind,
    Confidence,
    CoverageItem,
    Criterion,
    CrossKind,
    Document,
    Evidence,
    Finding,
    FindingStage,
    GraphSummary,
    Hypothesis,
    Relation,
    RequirementChain,
    SegmentCategory,
    SetAssessment,
    RelationKind,
    Requirement,
    ReviewedPair,
    Severity,
    StageReport,
    StageState,
)
from reqmind.analysis.rule_checks import document_findings
from reqmind.core.schemas import CrossResponse, TraceResponse
from reqmind.llm import prompts
from reqmind.llm.provider import LLMProvider
from reqmind.utils.text_utils import (
    canonical_id,
    content_tokens,
    find_references,
    id_prefix,
    jaccard,
    normalize,
    numbers_in,
    strip_id_prefix,
    text_similarity,
)

CONTEXT_SENSITIVE = {CrossKind.CONTRADICTION, CrossKind.NUMERIC_CONFLICT,
                     CrossKind.BUSINESS_RULE_INCONSISTENCY, CrossKind.LOGIC_INCONSISTENCY}
MAX_CANDIDATES = 40
MAX_CROSS_CHARS = 150_000
# words that restrict or override behaviour — typical source of contradictions between requirements
QUANTIFIER_RE = re.compile(
    r"\b(?:максимум|минимум|не более|не менее|не чаще|не реже|только|исключительно|всегда|никогда|"
    r"независимо от|по умолчанию|каждый|кажд\w+|один такой|единственн\w+|at most|only|always|never|regardless)\b",
    re.I,
)
COMMON_REQ_PREFIXES = {"REQ", "FR", "NFR", "BR", "TR", "SR", "UR", "UC", "US", "ФТ", "НФТ", "БП", "ТР", "ТРЕБ"}


@dataclass
class GraphOutcome:
    summary: GraphSummary
    findings: List[Finding]
    stage: StageReport
    hypotheses: List[Hypothesis] = None  # flow-gap questions (not defects)


COVERAGE_TARGETS = {SegmentCategory.FUNCTIONAL, SegmentCategory.BUSINESS_RULE}


def _fragments(doc: Optional[Document], reqs: List[Requirement]) -> List[dict]:
    if doc is None:
        return []
    used = {r.block_id for r in reqs}
    out = []
    for b in doc.blocks:
        if b.block_id in used or len(b.text.strip()) < 3:
            continue
        item = {"id": b.block_id, "section": b.locator.section or "", "text": b.text[:400]}
        if b.kind == BlockKind.HEADING:
            item["kind"] = "heading"
        out.append(item)
    return out[:300]


def _heading_evidence(doc: Optional[Document], reqs: List[Requirement], reasoning: str) -> List[Evidence]:
    """A set-level finding about a requirement contradicting its own section heading often quotes only the
    requirement. Attach the heading itself (verbatim from the document) as the second side of the evidence."""
    if doc is None or not reqs or not re.search(r"заголов|heading|подраздел", reasoning, re.I):
        return []
    out = []
    for r in reqs:
        leaf = (r.locator.section or "").split("›")[-1].strip()
        if not leaf:
            continue
        block = next((b for b in doc.blocks if b.kind == BlockKind.HEADING and b.text.strip() == leaf), None)
        if block is not None:
            out.append(Evidence(block_id=block.block_id, quote=block.text.strip(), locator=block.locator))
    return out


def compute_coverage(reqs: List[Requirement], relations: List[Relation]) -> List[CoverageItem]:
    index = {r.internal_id: r for r in reqs}
    if not any(r.category == SegmentCategory.ACCEPTANCE for r in reqs):
        return []
    items = []
    for r in reqs:
        if r.category not in COVERAGE_TARGETS:
            continue
        by = sorted({rel.source for rel in relations if rel.kind == RelationKind.VERIFIES and rel.target == r.internal_id
                     and index.get(rel.source) and index[rel.source].category == SegmentCategory.ACCEPTANCE})
        items.append(CoverageItem(requirement_id=r.internal_id, verified_by=by))
    return items


def _sentence_with(text: str, token: str) -> str:
    idx = text.find(token)
    if idx < 0:
        return token
    start = max(text.rfind(".", 0, idx), text.rfind(";", 0, idx), text.rfind("\n", 0, idx)) + 1
    ends = [p for p in (text.find(".", idx + len(token)), text.find(";", idx + len(token)),
                        text.find("\n", idx + len(token))) if p != -1]
    end = min(ends) if ends else len(text)
    return text[start:end].strip() or token


def deterministic_graph(reqs: List[Requirement]):
    g = nx.DiGraph()
    for r in reqs:
        g.add_node(r.internal_id)
    by_canon: Dict[str, List[Requirement]] = {}
    for r in reqs:
        if r.original_id:
            by_canon.setdefault(canonical_id(r.original_id), []).append(r)
    known_prefixes = {id_prefix(r.original_id) for r in reqs if r.original_id} | COMMON_REQ_PREFIXES
    relations: List[Relation] = []
    findings: List[Finding] = []

    for r in reqs:
        own = canonical_id(r.original_id) if r.original_id else None
        seen: Set[str] = set()
        for ref in find_references(r.text):
            cref = canonical_id(ref)
            if cref == own or cref in seen:
                continue
            seen.add(cref)
            targets = by_canon.get(cref)
            if targets:
                for t in targets:
                    g.add_edge(r.internal_id, t.internal_id, kind=RelationKind.REFERENCES.value)
                    relations.append(Relation(source=r.internal_id, target=t.internal_id,
                                              kind=RelationKind.REFERENCES, evidence=ref))
            elif id_prefix(ref) in known_prefixes:
                quote = _sentence_with(r.text, ref)
                findings.append(Finding(
                    stage=FindingStage.STRUCTURE,
                    requirement_ids=[r.internal_id],
                    evidence=[Evidence(requirement_id=r.internal_id, quote=quote, locator=r.locator)],
                    problem_type=CROSS_KIND_RU[CrossKind.BROKEN_REFERENCE],
                    criterion=Criterion.TRACEABLE,
                    cross_kind=CrossKind.BROKEN_REFERENCE,
                    explanation=f"Требование ссылается на {ref}, но требование с таким ID в документе отсутствует.",
                    impact="Поведение, которое должно быть определено связанным требованием, остаётся неизвестным; "
                           "трассировка и тестирование зависимой функции невозможны.",
                    recommendation=f"Добавить требование {ref} или исправить ссылку на существующий ID.",
                    severity=Severity.MEDIUM,
                    confidence=Confidence.HIGH,
                ))

    for cid, owners in by_canon.items():
        if len(owners) > 1:
            findings.append(Finding(
                stage=FindingStage.STRUCTURE,
                requirement_ids=[o.internal_id for o in owners],
                evidence=[Evidence(requirement_id=o.internal_id, quote=o.original_id or cid, locator=o.locator)
                          for o in owners],
                problem_type="Повторяющийся идентификатор требования",
                criterion=Criterion.TRACEABLE,
                explanation=f"Один и тот же ID {owners[0].original_id} присвоен {len(owners)} разным требованиям.",
                impact="Ссылки, трассировка и отчёты о тестировании по этому ID становятся неоднозначными.",
                recommendation="Присвоить каждому требованию уникальный идентификатор.",
                severity=Severity.MEDIUM,
                confidence=Confidence.HIGH,
            ))

    candidates: List[dict] = []
    tokens = {r.internal_id: content_tokens(r.text) for r in reqs}
    nums = {r.internal_id: set(numbers_in(strip_id_prefix(normalize(r.text)))) for r in reqs}
    for a, b in combinations(reqs, 2):
        na, nb = strip_id_prefix(normalize(a.text)), strip_id_prefix(normalize(b.text))
        if na and na == nb:
            findings.append(Finding(
                stage=FindingStage.STRUCTURE,
                requirement_ids=[a.internal_id, b.internal_id],
                evidence=[Evidence(requirement_id=a.internal_id, quote=a.text, locator=a.locator),
                          Evidence(requirement_id=b.internal_id, quote=b.text, locator=b.locator)],
                problem_type=CROSS_KIND_RU[CrossKind.DUPLICATE],
                criterion=Criterion.NON_REDUNDANT,
                cross_kind=CrossKind.DUPLICATE,
                explanation="Два требования имеют идентичную формулировку.",
                impact="Риск расхождения при будущих изменениях; двойной учёт при трассировке и тестировании.",
                recommendation="Оставить одно требование, второе удалить или заменить ссылкой.",
                severity=Severity.LOW,
                confidence=Confidence.HIGH,
            ))
            continue
        overlap = jaccard(tokens[a.internal_id], tokens[b.internal_id])
        sim = text_similarity(a.text, b.text)
        reason = None
        if sim >= 0.8:
            reason = f"почти совпадающий текст (сходство {sim:.2f})"
        elif overlap >= 0.3 and nums[a.internal_id] and nums[b.internal_id] and nums[a.internal_id] != nums[b.internal_id]:
            reason = f"общие термины (Жаккар {overlap:.2f}) и разные числовые значения"
        kind = "numeric_or_duplicate"
        common = tokens[a.internal_id] & tokens[b.internal_id]
        if reason is None and len(common) >= 2:
            qa, qb = QUANTIFIER_RE.search(a.text), QUANTIFIER_RE.search(b.text)
            acc = {a.category, b.category} & {SegmentCategory.ACCEPTANCE}
            rules = {SegmentCategory.FUNCTIONAL, SegmentCategory.BUSINESS_RULE}
            if acc and (a.category in rules or b.category in rules):
                reason = ("критерий приёмки и правило с общими терминами — подставить исходные условия в правило "
                          "и сверить ожидаемый результат")
                kind = "acceptance_vs_rule"
            elif (qa or qb) and a.category != SegmentCategory.ACCEPTANCE and b.category != SegmentCategory.ACCEPTANCE:
                word = (qa or qb).group(0)
                reason = f"ограничитель «{word}» и общий предмет — проверить, не заставляет ли одно требование нарушить другое"
                kind = "quantifier"
        if reason:
            candidates.append({"ids": [a.internal_id, b.internal_id], "reason": reason, "kind": kind,
                               "score": max(sim, overlap, 0.05 * len(common))})
    candidates.sort(key=lambda c: -c["score"])
    return g, relations, findings, candidates[:MAX_CANDIDATES]


def _offline_candidate_findings(candidates: List[dict], reqs: Dict[str, Requirement]) -> List[Finding]:
    out = []
    for c in candidates:
        if c.get("kind", "numeric_or_duplicate") != "numeric_or_duplicate":
            continue  # semantic hints are only meaningful for the LLM check
        a, b = (reqs[i] for i in c["ids"])
        dup = c["reason"].startswith("почти")
        out.append(Finding(
            stage=FindingStage.CROSS,
            requirement_ids=c["ids"],
            evidence=[Evidence(requirement_id=a.internal_id, quote=a.text, locator=a.locator),
                      Evidence(requirement_id=b.internal_id, quote=b.text, locator=b.locator)],
            problem_type=("Возможное дублирование" if dup else "Возможный конфликт числовых значений"),
            criterion=Criterion.NON_REDUNDANT if dup else Criterion.CONSISTENT,
            cross_kind=CrossKind.DUPLICATE if dup else CrossKind.NUMERIC_CONFLICT,
            explanation=f"Программный кандидат: {c['reason']}. Без семантической проверки контекста "
                        "(роли, условия, тип операции) это не может считаться подтверждённым дефектом.",
            impact="Если контекст совпадает — разработчик получит противоречивые или дублирующие требования.",
            recommendation="Проверить, относятся ли требования к одной операции и одним условиям; при совпадении — согласовать.",
            severity=Severity.MEDIUM if not dup else Severity.LOW,
            confidence=Confidence.LOW,
        ))
    return out


def build_graph(reqs: List[Requirement], provider: Optional[LLMProvider],
                doc: Optional[Document] = None) -> GraphOutcome:
    g, relations, findings, candidates = deterministic_graph(reqs)
    index = {r.internal_id: r for r in reqs}
    reviewed: List[ReviewedPair] = []
    chains: List[RequirementChain] = []
    set_assessment: List[SetAssessment] = []
    hypotheses: List[Hypothesis] = []
    fragments = _fragments(doc, reqs)
    fragment_ids = {f["id"] for f in fragments}
    calls_before = provider.calls if provider else 0
    state, detail = StageState.OK, ""

    if provider is None:
        findings.extend(_offline_candidate_findings(candidates, index))
        state, detail = StageState.SKIPPED, "LLM отключён: только программный анализ связей и кандидатов"
    elif len(reqs) >= 2:
        payload = [{"id": r.internal_id, "original_id": r.original_id or "", "type": r.category.value,
                    "section": r.locator.section or "", "text": r.text} for r in reqs]
        chunks: List[List[dict]] = [payload]
        if sum(len(p["text"]) for p in payload) > MAX_CROSS_CHARS:
            chunks, cur, size = [], [], 0
            for p in payload:
                if cur and size + len(p["text"]) > MAX_CROSS_CHARS:
                    chunks.append(cur)
                    cur, size = [], 0
                cur.append(p)
                size += len(p["text"])
            chunks.append(cur)
            detail = f"набор разбит на {len(chunks)} части — связи между частями проверены только программно; "
        known = [r.original_id for r in reqs if r.original_id] + [r.internal_id for r in reqs]
        failures = 0
        def add_relations(rels) -> None:
            for rel in rels:
                if rel.source_id in index and rel.target_id in index and rel.source_id != rel.target_id:
                    if any(x.source == rel.source_id and x.target == rel.target_id and x.kind == rel.relation
                           for x in relations):
                        continue
                    explicit = bool(rel.explicit) or g.has_edge(rel.source_id, rel.target_id)
                    g.add_edge(rel.source_id, rel.target_id, kind=rel.relation.value)
                    relations.append(Relation(source=rel.source_id, target=rel.target_id, kind=rel.relation,
                                              evidence=rel.evidence[:300], origin="llm", explicit=explicit))

        # --- call 1: consistency of the set -------------------------------------
        cross_calls = 0
        for chunk, focus in [(c, f) for c in chunks for f in prompts.CROSS_FOCUSES]:
            cross_calls += 1
            ids = {p["id"] for p in chunk}
            cand = [{"ids": c["ids"], "reason": c["reason"]} for c in candidates if set(c["ids"]) <= ids]
            try:
                resp = provider.generate("cross", prompts.CROSS_SYSTEM,
                                         prompts.cross_prompt(chunk, cand, known, fragments, focus), CrossResponse)
            except LLMAuthError:
                raise
            except LLMError as exc:
                failures += 1
                detail += f"ошибка LLM (согласованность): {exc}; "
                continue
            add_relations(resp.relations)
            for iss in resp.issues:
                rids = [i for i in dict.fromkeys(iss.requirement_ids) if i in index]
                bids = [i for i in dict.fromkeys(iss.requirement_ids) if i in fragment_ids]
                if not rids and not bids:
                    continue
                if iss.issue_kind in CONTEXT_SENSITIVE and not iss.same_context:
                    if not any(set(p.requirement_ids) == set(rids + bids) for p in reviewed):
                        reviewed.append(ReviewedPair(requirement_ids=rids + bids, reason=iss.context_analysis[:500]))
                    continue
                evidence = []
                for q in iss.quotes:
                    if q.requirement_id in fragment_ids:
                        evidence.append(Evidence(block_id=q.requirement_id, quote=q.quote))
                    else:
                        evidence.append(Evidence(requirement_id=q.requirement_id, quote=q.quote))
                if len(rids) + len(bids) < 2:
                    evidence += _heading_evidence(doc, [index[i] for i in rids],
                                                  " ".join((iss.explanation, iss.context_analysis)))
                findings.append(Finding(
                    stage=FindingStage.CROSS,
                    requirement_ids=rids,
                    evidence=evidence,
                    problem_type=CROSS_KIND_RU[iss.issue_kind],
                    criterion=CROSS_KIND_CRITERION[iss.issue_kind],
                    cross_kind=iss.issue_kind,
                    context_analysis=iss.context_analysis,
                    explanation=iss.explanation,
                    impact=iss.impact,
                    recommendation=iss.recommendation,
                    severity=iss.severity,
                    confidence=iss.confidence,
                ))

        # --- call 2: Traceability & Coverage ---------------------------------------
        gaps_text = [f"{f.problem_type}: «{f.evidence[0].quote[:120]}»" for f in document_findings(doc, {})] if doc else []
        trace_failures = 0
        for chunk in chunks:
            try:
                tr = provider.generate("trace", prompts.TRACE_SYSTEM,
                                       prompts.trace_prompt(chunk, known, fragments, gaps_text), TraceResponse)
            except LLMAuthError:
                raise
            except LLMError as exc:
                trace_failures += 1
                detail += f"ошибка LLM (трассировка): {exc}; "
                continue
            add_relations(tr.relations)
            for ch in tr.chains:
                steps = [i for i in ch.steps if i in index]
                if len(steps) >= 2:
                    chains.append(RequirementChain(name=ch.name[:120], steps=steps, basis=ch.basis[:300]))
            for gap in tr.flow_gaps:
                if gap.requirement_id not in index:
                    continue
                scenario = f"Цепочка «{gap.chain_name[:80]}»: {gap.gap}"
                h = Hypothesis(requirement_id=gap.requirement_id, scenario=scenario, question=gap.question,
                               quote=gap.quote)
                if gap.text_obliges:
                    key = f"GAP-{len(hypotheses) + 1:03d}"
                    sev = gap.severity
                    if SEVERITY_ORDER[sev] < SEVERITY_ORDER[Severity.MEDIUM]:
                        sev = Severity.MEDIUM  # a missing outcome is a gap, not a blocker by itself
                    findings.append(Finding(
                        stage=FindingStage.CROSS, cross_kind=CrossKind.MISSING_FLOW,
                        requirement_ids=[gap.requirement_id],
                        evidence=[Evidence(requirement_id=gap.requirement_id, quote=gap.quote)],
                        problem_type=f"Неописанный исход: {gap.gap[:110]}",
                        criterion=Criterion.COMPLETE,
                        context_analysis=f"Сценарий «{gap.chain_name}». {gap.justification}",
                        explanation=gap.question,
                        impact="Разработчики и тестировщики реализуют и проверят разное поведение для этого исхода.",
                        recommendation="Описать ожидаемое поведение системы для этого исхода шага сценария.",
                        severity=sev, confidence=Confidence.MEDIUM, draft_key=key,
                    ))
                    h.outcome, h.finding_ref = "PROMOTED", key
                hypotheses.append(h)
            for sa in tr.set_assessment:
                if not any(x.characteristic == sa.characteristic for x in set_assessment):
                    set_assessment.append(SetAssessment(characteristic=sa.characteristic, verdict=sa.verdict,
                                                        comment=sa.comment[:600],
                                                        refs=[r for r in sa.refs if r in index or r in fragment_ids]))
        if trace_failures and not failures:
            state = StageState.DEGRADED
        if failures == cross_calls:
            state = StageState.FAILED
            findings.extend(_offline_candidate_findings(candidates, index))
        elif failures:
            state = StageState.DEGRADED

    isolated = [n for n in g.nodes if g.degree(n) == 0]
    summary = GraphSummary(
        nodes=g.number_of_nodes(), edges=g.number_of_edges(), relations=relations,
        isolated=isolated if len(reqs) > 1 else [],
        components=nx.number_weakly_connected_components(g) if g.number_of_nodes() else 0,
        candidate_pairs=[c["ids"] for c in candidates], reviewed_non_conflicts=reviewed,
        chains=chains, set_assessment=set_assessment, coverage=compute_coverage(reqs, relations),
    )
    detail += ("; " if detail and not detail.endswith("; ") else "") + f"узлов {summary.nodes}, связей {summary.edges}, кандидатов {len(candidates)}, " \
              f"снято как разные контексты: {len(reviewed)}, цепочек: {len(chains)}, пробелов в цепочках: {len(hypotheses)}"
    stage = StageReport(name="ReqGraph — связи и проверка набора", state=state, detail=detail,
                        llm_calls=(provider.calls - calls_before) if provider else 0)
    return GraphOutcome(summary, findings, stage, hypotheses)

