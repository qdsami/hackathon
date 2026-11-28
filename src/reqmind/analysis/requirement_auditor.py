"""Stage 5: individual audit of every requirement against 8 quality criteria."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from reqmind.analysis.rule_checks import lexical_findings
from reqmind.core.exceptions import LLMAuthError, LLMError
from reqmind.core.models import (
    INDIVIDUAL_CRITERIA,
    AssessmentVerdict,
    CriterionResult,
    Evidence,
    Finding,
    FindingStage,
    Requirement,
    RequirementAudit,
    StageReport,
    StageState,
)
from reqmind.core.schemas import AuditResponse
from reqmind.llm import prompts
from reqmind.llm.provider import LLMProvider

BATCH_SIZE = 10


@dataclass
class AuditOutcome:
    audits: List[RequirementAudit]
    findings: List[Finding]
    stage: StageReport


def req_payload(r: Requirement) -> dict:
    return {"id": r.internal_id, "original_id": r.original_id or "", "type": r.category.value,
            "text": r.text, "context": r.context[:400]}


def audit_requirements(requirements: List[Requirement], provider: Optional[LLMProvider],
                       glossary: List[str]) -> AuditOutcome:
    findings: List[Finding] = []
    for r in requirements:
        findings.extend(lexical_findings(r))

    audits: Dict[str, RequirementAudit] = {}
    failed = 0
    calls_before = provider.calls if provider else 0
    errors: List[str] = []
    digest = prompts.digest(requirements)
    if provider is not None:
        for i in range(0, len(requirements), BATCH_SIZE):
            batch = requirements[i:i + BATCH_SIZE]
            ids = {r.internal_id for r in batch}
            try:
                resp = provider.generate("audit", prompts.AUDIT_SYSTEM,
                                         prompts.audit_prompt([req_payload(r) for r in batch], glossary,
                                                              digest),
                                         AuditResponse)
            except LLMAuthError:
                raise
            except LLMError as exc:
                failed += len(batch)
                errors.append(str(exc))
                continue
            for item in resp.items:
                if item.requirement_id not in ids or item.requirement_id in audits:
                    continue
                by_crit = {a.criterion: a for a in item.assessments}
                results = []
                issue_criteria = {iss.criterion for iss in item.issues}
                for c in INDIVIDUAL_CRITERIA:
                    a = by_crit.get(c)
                    if a is None:
                        results.append(CriterionResult(criterion=c, verdict=AssessmentVerdict.UNCERTAIN,
                                                       comment="Модель не дала оценку по критерию"))
                        continue
                    verdict = AssessmentVerdict.ISSUE if c in issue_criteria else a.verdict
                    results.append(CriterionResult(criterion=c, verdict=verdict, comment=a.comment))
                audits[item.requirement_id] = RequirementAudit(requirement_id=item.requirement_id,
                                                               results=results, overall=item.overall)
                for iss in item.issues:
                    findings.append(Finding(
                        stage=FindingStage.INDIVIDUAL,
                        requirement_ids=[item.requirement_id],
                        evidence=[Evidence(requirement_id=item.requirement_id, quote=iss.quote)],
                        problem_type=iss.problem_type,
                        criterion=iss.criterion,
                        explanation=iss.explanation,
                        impact=iss.impact,
                        recommendation=iss.recommendation,
                        severity=iss.severity,
                        confidence=iss.confidence,
                    ))
            # requirements the model silently skipped
            for r in batch:
                if r.internal_id not in audits:
                    failed += 1

    out: List[RequirementAudit] = []
    for r in requirements:
        a = audits.get(r.internal_id)
        if a is None:
            a = RequirementAudit(requirement_id=r.internal_id, audited=False,
                                 overall=("LLM-аудит отключён (offline): выполнены только программные проверки"
                                          if provider is None else "LLM-аудит для требования не выполнен"))
        out.append(a)

    if provider is None:
        stage = StageReport(name="Индивидуальный аудит", state=StageState.SKIPPED,
                            detail="LLM отключён: выполнены только лексические проверки")
    elif failed and failed >= len(requirements):
        stage = StageReport(name="Индивидуальный аудит", state=StageState.FAILED,
                            detail="; ".join(errors)[:500] or "модель не вернула результаты")
    elif failed:
        stage = StageReport(name="Индивидуальный аудит", state=StageState.DEGRADED,
                            detail=f"не проверено LLM: {failed} требований. " + "; ".join(errors)[:300])
    else:
        stage = StageReport(name="Индивидуальный аудит", state=StageState.OK,
                            detail=f"проверено требований: {len(requirements)}")
    stage.llm_calls = (provider.calls - calls_before) if provider else 0
    return AuditOutcome(out, findings, stage)
