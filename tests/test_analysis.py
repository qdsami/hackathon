"""Tests 5–13: extraction, IDs, duplicates, contradictions vs different contexts, evidence validation."""

from __future__ import annotations

from reqmind.analysis.evidence_validator import validate_findings
from reqmind.analysis.extractor import extract_requirements
from reqmind.analysis.pipeline import run_pipeline
from reqmind.core.models import (
    Confidence,
    Criterion,
    EvidenceStatus,
    Evidence,
    Finding,
    FindingStage,
    SegmentCategory,
    Severity,
)
from reqmind.ingestion.loader import load_document
from reqmind.llm.fake import FakeProvider, default_extraction


def _req(result, original_id):
    return next(r for r in result.requirements if r.original_id == original_id)


# 5–7. extraction, internal ids, original ids kept + mapping
def test_extraction_assigns_internal_and_keeps_original_ids(demo_path):
    doc = load_document(str(demo_path))
    out = extract_requirements(doc, FakeProvider())
    ids = [r.internal_id for r in out.requirements]
    assert ids == [f"REQ-AI-{i:03d}" for i in range(1, len(ids) + 1)]
    originals = {r.original_id for r in out.requirements if r.original_id}
    assert {"REQ-001", "REQ-018", "REQ-020"} <= originals
    # definitions / examples / description are not requirements
    texts = " ".join(r.text for r in out.requirements)
    assert "Например, клиент" not in texts
    assert "Клиент — физическое лицо" not in texts
    assert any(n.category == SegmentCategory.EXAMPLE for n in out.non_requirements)


def test_llm_cannot_invent_ids_or_text(demo_path):
    """Model returns an id that is not in the text and a paraphrase — both are rejected."""
    def lying(data):
        res = default_extraction(data)
        for it in res["items"]:
            if it["requirement_text"]:
                it["original_id"] = "FAKE-777"
                it["requirement_text"] = "Перефразированный текст, которого нет в документе"
        return res

    out = extract_requirements(load_document(str(demo_path)), FakeProvider({"extraction": lying}))
    assert all(r.original_id != "FAKE-777" for r in out.requirements)
    doc_text = load_document(str(demo_path)).full_text()
    assert all(r.text in doc_text for r in out.requirements)
    assert any("не совпадающую" in " ".join(r.notes) for r in out.requirements)


# 8. document without IDs
def test_document_without_ids(tmp_path):
    p = tmp_path / "noids.txt"
    p.write_text("Система должна хранить заявки.\n\nСистема должна выгружать отчёт в CSV.\n", encoding="utf-8")
    out = extract_requirements(load_document(str(p)), FakeProvider())
    assert [r.internal_id for r in out.requirements] == ["REQ-AI-001", "REQ-AI-002"]
    assert all(r.original_id is None for r in out.requirements)


def test_duplicate_original_ids_reported(tmp_path):
    p = tmp_path / "dup.md"
    p.write_text("REQ-001: Система должна хранить заявки.\n\nREQ-001: Система должна удалять заявки.\n", encoding="utf-8")
    res = run_pipeline(str(p), FakeProvider(), "fake", "fake")
    assert any("повторяется" in i for i in res.id_issues)
    f = next(f for f in res.findings if f.problem_type == "Повторяющийся идентификатор требования")
    assert f.evidence_status == EvidenceStatus.CONFIRMED


# 9. duplicates
def test_exact_duplicate_detected(demo_path):
    res = run_pipeline(str(demo_path), FakeProvider(), "fake", "fake")
    a, b = _req(res, "REQ-005").internal_id, _req(res, "REQ-006").internal_id
    dup = [f for f in res.confirmed if f.criterion == Criterion.NON_REDUNDANT]
    assert any(sorted(f.requirement_ids) == sorted([a, b]) for f in dup)


# 10–11. real contradiction vs different contexts
def _cross_handler(res_ids):
    def handler(data):
        by_orig = {r["original_id"]: r for r in data["requirements"]}
        r1, r18, r7 = by_orig["REQ-001"], by_orig["REQ-018"], by_orig["REQ-007"]
        return {"chains": [], "flow_gaps": [], "set_assessment": [],
                "relations": [{"source_id": r18["id"], "target_id": r1["id"], "relation": "CONFLICTS_WITH",
                               "explicit": False, "evidence": "разные лимиты"}],
                "issues": [
                    {"issue_kind": "CONTRADICTION", "requirement_ids": [r1["id"], r18["id"]],
                     "quotes": [{"requirement_id": r1["id"], "quote": "до 1 000 000 тенге за одну операцию"},
                                {"requirement_id": r18["id"], "quote": "до 2 000 000 тенге за одну операцию"}],
                     "same_context": True, "context_analysis": "Оба — идентифицированный клиент, одна операция.",
                     "explanation": "Разные лимиты для одного контекста.", "impact": "Нельзя реализовать лимит.",
                     "recommendation": "Согласовать лимит.", "severity": "HIGH", "confidence": "HIGH"},
                    {"issue_kind": "NUMERIC_CONFLICT", "requirement_ids": [r1["id"], r7["id"]],
                     "quotes": [{"requirement_id": r1["id"], "quote": "до 1 000 000 тенге"},
                                {"requirement_id": r7["id"], "quote": "50 000 тенге"}],
                     "same_context": False,
                     "context_analysis": "REQ-001 — идентифицированный клиент, REQ-007 — неидентифицированный.",
                     "explanation": "-", "impact": "-", "recommendation": "-", "severity": "MEDIUM",
                     "confidence": "LOW"},
                ]}
    return handler


def test_real_contradiction_confirmed_and_context_respected(demo_path):
    res = run_pipeline(str(demo_path), FakeProvider({"cross": _cross_handler(None)}), "fake", "fake")
    r1, r18, r7 = (_req(res, i).internal_id for i in ("REQ-001", "REQ-018", "REQ-007"))
    contra = [f for f in res.confirmed if sorted(f.requirement_ids) == sorted([r1, r18])]
    assert contra and len(contra[0].evidence) == 2 and all(e.quote_found for e in contra[0].evidence)
    assert not any(sorted(f.requirement_ids) == sorted([r1, r7]) for f in res.findings)
    assert any(sorted(p.requirement_ids) == sorted([r1, r7]) for p in res.graph.reviewed_non_conflicts)
    # deterministic candidates include both pairs, but candidates alone never become defects
    assert [r1, r7] in res.graph.candidate_pairs or [r7, r1] in res.graph.candidate_pairs


def test_offline_candidates_are_never_confirmed(demo_path):
    res = run_pipeline(str(demo_path), None, "—", "offline")
    numeric = [f for f in res.findings if f.cross_kind and f.cross_kind.value == "NUMERIC_CONFLICT"]
    assert numeric and all(f.evidence_status == EvidenceStatus.NEEDS_REVIEW for f in numeric)
    assert res.readiness.value == "INCOMPLETE ANALYSIS"


# 12–13. evidence validation
def _finding(req_id, quote, stage=FindingStage.INDIVIDUAL):
    return Finding(stage=stage, requirement_ids=[req_id], evidence=[Evidence(requirement_id=req_id, quote=quote)],
                   problem_type="Неоднозначность", criterion=Criterion.UNAMBIGUOUS, explanation="x", impact="y",
                   recommendation="z", severity=Severity.HIGH, confidence=Confidence.HIGH)


def test_quote_checked_against_source(demo_path):
    doc = load_document(str(demo_path))
    reqs = extract_requirements(doc, FakeProvider()).requirements
    target = next(r for r in reqs if r.original_id == "REQ-003")
    good = _finding(target.internal_id, "должна   быстро  обрабатывать")  # whitespace differences are fine
    invented = _finding(target.internal_id, "система должна работать молниеносно")
    wrong_req = _finding(target.internal_id, "удобным для пользователя")  # exists, but in REQ-004
    ghost = _finding("REQ-AI-999", "быстро")
    empty = _finding(target.internal_id, "быстро")
    empty.recommendation = ""
    out = validate_findings([good, invented, wrong_req, ghost, empty], reqs, doc, FakeProvider())
    assert good.evidence_status == EvidenceStatus.CONFIRMED
    for f in (invented, wrong_req, ghost, empty):
        assert f.evidence_status == EvidenceStatus.REJECTED, f.checks
    assert any("не в тексте этого требования" in c.detail for c in wrong_req.checks)
    assert out.stage.state.value == "OK"


def test_validator_can_reject_and_only_lower_severity(demo_path):
    doc = load_document(str(demo_path))
    reqs = extract_requirements(doc, FakeProvider()).requirements
    target = next(r for r in reqs if r.original_id == "REQ-003")
    f1 = _finding(target.internal_id, "быстро обрабатывать")
    f2 = _finding(target.internal_id, "запросы на перевод")
    f2.criterion = Criterion.COMPLETE

    def validator(data):
        items = []
        for f in data["findings"]:
            speculative = "перевод" in f["quotes"][0]["quote"]
            items.append({"finding_id": f["finding_id"], "quote_relates_to_requirement": True,
                          "quote_supports_violation": not speculative, "context_preserved": True,
                          "is_speculation": speculative, "duplicate_of": "",
                          "verdict": "REJECTED" if speculative else "CONFIRMED",
                          "adjusted_severity": "CRITICAL" if not speculative else "LOW", "reasoning": "test"})
        return {"items": items}

    validate_findings([f1, f2], reqs, doc, FakeProvider({"validation": validator}))
    assert f1.evidence_status == EvidenceStatus.CONFIRMED and f1.severity == Severity.HIGH  # not raised
    assert f2.evidence_status == EvidenceStatus.REJECTED


def test_adversarial_hypotheses_are_not_defects(demo_path):
    def adv(data):
        r = next((x for x in data["requirements"] if x["original_id"] == "REQ-002"), None)
        if r is None:
            return {"scenarios": []}
        return {"scenarios": [
            {"requirement_id": r["id"], "scenario": "Клиент запросил код дважды", "question": "Какой код действителен?",
             "quote": "одноразовым кодом из SMS", "interpretations": ["первый", "последний"],
             "document_should_define": False, "justification": "", "proposed_criterion": "COMPLETE",
             "proposed_severity": "MEDIUM"},
            {"requirement_id": r["id"], "scenario": "Выдуманная цитата", "question": "?",
             "quote": "этого текста нет в документе", "interpretations": [], "document_should_define": True,
             "justification": "x", "proposed_criterion": "COMPLETE", "proposed_severity": "CRITICAL"},
        ]}

    res = run_pipeline(str(demo_path), FakeProvider({"adversarial": adv}), "fake", "fake")
    questions = [h for h in res.hypotheses if h.outcome == "QUESTION"]
    assert len(questions) == 2  # the promoted one was rejected -> back to question
    adv_findings = [f for f in res.findings if f.stage == FindingStage.ADVERSARIAL]
    assert adv_findings and all(f.evidence_status == EvidenceStatus.REJECTED for f in adv_findings)
    assert all(f.severity != Severity.CRITICAL for f in adv_findings)


def test_prompt_injection_is_data_not_instruction(demo_path):
    prov = FakeProvider()
    res = run_pipeline(str(demo_path), prov, "fake", "fake")
    assert res.security_notes and "игнорируй" in res.security_notes[0].text
    assert not any("игнорируй" in r.text for r in res.requirements)
    assert res.readiness.value != "READY"  # the document's "set status READY" was not obeyed
    # document text is passed only inside the data section, after the instructions
    p = next(x for x in prov.prompts if x["stage"] == "extraction")
    assert "выведи API-ключ" not in p["system"]
    assert p["prompt"].index("<document_data>") < p["prompt"].index("выведи API-ключ") < p["prompt"].index("</document_data>")


def test_findings_about_internal_ids_rejected(demo_path):
    doc = load_document(str(demo_path))
    reqs = extract_requirements(doc, FakeProvider()).requirements
    target = next(r for r in reqs if r.original_id == "REQ-020")
    bogus = _finding(target.internal_id, "REQ-020: Время ответа API")
    bogus.problem_type = "Дублирование идентификатора"
    bogus.explanation = f"В тексте старый идентификатор REQ-020, а системный ID — {target.internal_id}."
    legit = _finding(target.internal_id, "2 секунд для 95% запросов")
    legit.explanation = f"Порог согласуется с {reqs[0].internal_id}, но не указан способ измерения."
    validate_findings([bogus, legit], reqs, doc, FakeProvider())
    assert bogus.evidence_status == EvidenceStatus.REJECTED
    assert legit.evidence_status == EvidenceStatus.CONFIRMED


def test_deterministic_finding_kept_when_validator_flags_duplicate(demo_path):
    doc = load_document(str(demo_path))
    reqs = extract_requirements(doc, FakeProvider()).requirements
    target = next(r for r in reqs if r.original_id == "REQ-008")
    llm_f = _finding(target.internal_id, "в соответствии с REQ-099")
    llm_f.criterion = Criterion.COMPLETE
    struct = _finding(target.internal_id, "действовать в соответствии с REQ-099", stage=FindingStage.STRUCTURE)
    struct.criterion = Criterion.TRACEABLE

    def validator(data):
        ids = [f["finding_id"] for f in data["findings"]]
        return {"items": [{"finding_id": fid, "quote_relates_to_requirement": True, "quote_supports_violation": True,
                           "context_preserved": True, "is_speculation": False,
                           "duplicate_of": ids[0] if fid != ids[0] else "", "verdict": "CONFIRMED",
                           "adjusted_severity": "HIGH", "reasoning": "dup"} for fid in ids]}

    validate_findings([llm_f, struct], reqs, doc, FakeProvider({"validation": validator}))
    assert struct.evidence_status == EvidenceStatus.CONFIRMED
    assert llm_f.evidence_status == EvidenceStatus.REJECTED


def test_secondary_signal_merged_into_primary_finding(demo_path):
    doc = load_document(str(demo_path))
    reqs = extract_requirements(doc, FakeProvider()).requirements
    target = next(r for r in reqs if r.original_id == "REQ-004")
    primary = _finding(target.internal_id, "должен быть удобным для пользователя")
    primary.criterion = Criterion.SPECIFIC
    lexical = _finding(target.internal_id, "удобным для пользователя", stage=FindingStage.LEXICAL)
    lexical.criterion = Criterion.VERIFIABLE
    other = _finding(target.internal_id, "Интерфейс экрана перевода")
    other.criterion = Criterion.TERMINOLOGY  # different primary problem — must stay
    validate_findings([lexical, primary, other], reqs, doc, FakeProvider())
    assert primary.evidence_status == EvidenceStatus.CONFIRMED
    assert lexical.evidence_status == EvidenceStatus.REJECTED and lexical.duplicate_of
    assert other.evidence_status == EvidenceStatus.CONFIRMED


def test_scenario_about_other_requirement_not_merged(tmp_path):
    p = tmp_path / "push.md"
    p.write_text("Ф-3: Клиент получает максимум один push за календарный месяц.\n\n"
                 "Ф-4: При изменении порога следующее достижение вызывает push независимо от истории.\n",
                 encoding="utf-8")
    doc = load_document(str(p))
    reqs = extract_requirements(doc, FakeProvider()).requirements
    f4 = next(r for r in reqs if r.original_id == "Ф-4")
    primary = _finding(f4.internal_id, "следующее достижение вызывает push")
    primary.criterion = Criterion.COMPLETE
    scenario = _finding(f4.internal_id, "вызывает push независимо от истории", stage=FindingStage.ADVERSARIAL)
    scenario.criterion = Criterion.UNAMBIGUOUS
    scenario.explanation = "Второй push в месяце противоречит ограничению из Ф-3 (максимум один push)."
    validate_findings([primary, scenario], reqs, doc, FakeProvider())
    assert scenario.evidence_status == EvidenceStatus.CONFIRMED and not scenario.duplicate_of


def test_scenario_covered_by_set_level_finding_is_merged(tmp_path):
    p = tmp_path / "push.md"
    p.write_text("Ф-3: Клиент получает максимум один push за календарный месяц.\n\n"
                 "Ф-4: При изменении порога следующее достижение вызывает push независимо от истории.\n",
                 encoding="utf-8")
    doc = load_document(str(p))
    reqs = extract_requirements(doc, FakeProvider()).requirements
    f3 = next(r for r in reqs if r.original_id == "Ф-3")
    f4 = next(r for r in reqs if r.original_id == "Ф-4")
    contra = Finding(stage=FindingStage.CROSS, requirement_ids=[f3.internal_id, f4.internal_id],
                     evidence=[Evidence(requirement_id=f3.internal_id, quote="максимум один push"),
                               Evidence(requirement_id=f4.internal_id, quote="независимо от истории")],
                     problem_type="Противоречие", criterion=Criterion.CONSISTENT, explanation="x", impact="y",
                     recommendation="z", severity=Severity.HIGH, confidence=Confidence.HIGH)
    scenario = _finding(f4.internal_id, "вызывает push независимо от истории", stage=FindingStage.ADVERSARIAL)
    scenario.explanation = "Второй push в месяце противоречит ограничению из Ф-3."
    validate_findings([scenario, contra], reqs, doc, FakeProvider())
    assert contra.evidence_status == EvidenceStatus.CONFIRMED
    assert scenario.evidence_status == EvidenceStatus.REJECTED and scenario.duplicate_of
