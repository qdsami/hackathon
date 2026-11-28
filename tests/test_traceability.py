"""Hackathon document: single-letter IDs, document completeness, Traceability & Coverage in ReqGraph."""

from __future__ import annotations

from pathlib import Path

from reqmind.analysis.extractor import extract_requirements
from reqmind.analysis.pipeline import run_pipeline
from reqmind.analysis.rule_checks import document_findings
from reqmind.core.models import CrossKind, EvidenceStatus, FindingStage, SegmentCategory
from reqmind.ingestion.loader import load_document
from reqmind.llm.fake import FakeProvider
from reqmind.reporting.report_builder import MarkdownReport
from reqmind.utils.text_utils import detect_leading_id, find_references

HACK = Path(__file__).resolve().parents[1] / "docs" / "requirements.md"


def test_single_letter_ids():
    assert detect_leading_id("* **Ф-1.** Держатель карты задаёт порог") == "Ф-1"
    assert detect_leading_id("F-12: The system shall log") == "F-12"
    assert detect_leading_id("А 1 строка без дефиса") is None
    assert "Ф-3" in find_references("в соответствии с Ф-3 и ISO-9001")


def test_hackathon_document_extraction():
    doc = load_document(str(HACK))
    out = extract_requirements(doc, FakeProvider())
    ids = {r.original_id for r in out.requirements if r.original_id}
    assert {"Ф-1", "Ф-2", "Ф-3", "Ф-4"} <= ids
    cats = {r.category for r in out.requirements}
    assert {SegmentCategory.ACCEPTANCE, SegmentCategory.INTERFACE, SegmentCategory.DATA} <= cats
    f1 = next(r for r in out.requirements if r.original_id == "Ф-1")
    assert "Функциональные требования" in f1.locator.section and f1.locator.line_start == 37
    assert not any(r.text.strip() == "---" for r in out.requirements)


def test_document_completeness_findings():
    doc = load_document(str(HACK))
    texts = [f.evidence[0].quote for f in document_findings(doc, {})]
    assert any("заполняются тестировщиками" in t for t in texts)
    assert any("Prod: —" in t for t in texts)
    assert any("Swagger" in t for t in texts)
    assert any("Да / Нет" in t for t in texts)  # unfilled review checklist (aggregated)


def _block(doc, needle):
    return next(b for b in doc.blocks if needle in b.text)


def test_traceability_chain_gaps_coverage_and_fragments():
    doc = load_document(str(HACK))
    get_block = _block(doc, "REST type").block_id
    desc_block = _block(doc, "**Description**").block_id

    def ids(data):
        by = {r["original_id"]: r["id"] for r in data["requirements"] if r["original_id"]}
        acc = [r["id"] for r in data["requirements"] if r["type"] == "ACCEPTANCE"]
        frag_ids = {f["id"] for f in data["document_fragments"]}
        assert get_block in frag_ids and desc_block in frag_ids
        assert any(f.get("kind") == "heading" and "403" in f["text"] for f in data["document_fragments"])
        return by, acc

    def cross(data):
        ids(data)
        return {
            "relations": [],
            "issues": [{"issue_kind": "LOGIC_INCONSISTENCY", "requirement_ids": [desc_block, get_block],
                        "quotes": [{"requirement_id": desc_block, "quote": "Сохранение порога"},
                                   {"requirement_id": get_block, "quote": "GET"}],
                        "same_context": True, "context_analysis": "Один метод saveLimit.",
                        "explanation": "Метод сохранения объявлен как GET.", "impact": "Неверная семантика API.",
                        "recommendation": "Использовать POST/PUT.", "severity": "MEDIUM", "confidence": "HIGH"}],
        }

    def trace(data):
        by, acc = ids(data)
        assert any("заполняются тестировщиками" in g for g in data["document_gaps"])
        return {
            "relations": [{"source_id": acc[0], "target_id": by["Ф-3"], "relation": "VERIFIES",
                           "explicit": False, "evidence": "проверяет push при достижении"},
                          {"source_id": by["Ф-4"], "target_id": by["Ф-3"], "relation": "DEPENDS_ON",
                           "explicit": False, "evidence": "оба про отправку push"}],
            "chains": [{"name": "Покупка → уведомление", "steps": [by["Ф-2"], by["Ф-3"]], "basis": "BPMN"}],
            "flow_gaps": [
                {"chain_name": "Покупка → уведомление", "requirement_id": by["Ф-3"],
                 "gap": "push-сервис недоступен", "question": "Повторяется ли отправка push?",
                 "quote": "клиент получает push", "text_obliges": True, "justification": "шаг вводит отправку",
                 "severity": "CRITICAL"},
                {"chain_name": "Покупка → уведомление", "requirement_id": by["Ф-2"],
                 "gap": "покупка в иностранной валюте", "question": "Как пересчитывается валюта?",
                 "quote": "В расходы входят проведённые покупки", "text_obliges": False, "justification": "",
                 "severity": "LOW"},
            ],
            "set_assessment": [{"characteristic": "RANKED", "verdict": "ISSUE",
                                "comment": "Приоритеты не указаны.", "refs": [by["Ф-1"]]}],
        }

    res = run_pipeline(str(HACK), FakeProvider({"cross": cross, "trace": trace}), "fake", "fake")
    g = res.graph
    assert g.chains and g.chains[0].name == "Покупка → уведомление"
    gap = next(f for f in res.findings if f.cross_kind == CrossKind.MISSING_FLOW)
    assert gap.evidence_status == EvidenceStatus.CONFIRMED and gap.severity.value == "MEDIUM"  # capped
    assert any(h.outcome == "QUESTION" and "иностранной" in h.scenario for h in res.hypotheses)
    f3 = next(r for r in res.requirements if r.original_id == "Ф-3").internal_id
    assert any(c.requirement_id == f3 and c.verified_by for c in g.coverage)
    assert any(not rel.explicit for rel in g.relations)
    frag = next(f for f in res.findings if f.problem_type == "Логическая несогласованность")
    assert frag.evidence_status == EvidenceStatus.CONFIRMED and not frag.requirement_ids
    docs = [f for f in res.confirmed if f.stage == FindingStage.DOCUMENT]
    assert docs
    md = MarkdownReport(res).render()
    for needle in ("Список критичных дефектов", "Трассировка и покрытие", "Матрица трассировки",
                   "Свойства спецификации в целом", "Полнота документа", "Покупка → уведомление",
                   "Отсутствие лишних проектных решений", "тег v"):
        assert needle in md, needle


def test_semantic_candidate_pairs_for_contradictions():
    from reqmind.analysis.graph_builder import _offline_candidate_findings, deterministic_graph

    reqs = extract_requirements(load_document(str(HACK)), FakeProvider()).requirements
    orig = {r.internal_id: r.original_id for r in reqs}
    by_text = {r.internal_id: r.text for r in reqs}
    _, _, _, cands = deterministic_graph(reqs)
    pairs = {(frozenset(orig[i] or by_text[i][:20] for i in c["ids"]), c["kind"]) for c in cands}
    assert (frozenset({"Ф-3", "Ф-4"}), "quantifier") in pairs
    assert any(k == "acceptance_vs_rule" and "Ф-2" in p and any("31 января" in x for x in p) for p, k in pairs)
    # semantic hints never become offline findings
    index = {r.internal_id: r for r in reqs}
    offline = _offline_candidate_findings(cands, index)
    assert len(offline) == sum(1 for c in cands if c["kind"] == "numeric_or_duplicate")


def test_heading_attached_as_second_side():
    doc = load_document(str(HACK))
    reqs = extract_requirements(doc, FakeProvider()).requirements
    r404 = next(r for r in reqs if "Для чужой карты возвращается 404" in r.text)

    def cross(data):
        return {"relations": [], "issues": [{
            "issue_kind": "CONTRADICTION", "requirement_ids": [r404.internal_id],
            "quotes": [{"requirement_id": r404.internal_id, "quote": "Для чужой карты возвращается 404"}],
            "same_context": True, "context_analysis": "",
            "explanation": "Заголовок подраздела указывает на 403, а текст требует 404.",
            "impact": "Разные коды в реализации и тестах.", "recommendation": "Согласовать код.",
            "severity": "MEDIUM", "confidence": "HIGH"}]}

    res = run_pipeline(str(HACK), FakeProvider({"cross": cross}), "fake", "fake")
    f = next(x for x in res.findings if x.cross_kind == CrossKind.CONTRADICTION and r404.internal_id in x.requirement_ids
             and x.evidence_status == EvidenceStatus.CONFIRMED)
    assert any(e.block_id and "403" in e.quote for e in f.evidence)
