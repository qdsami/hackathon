"""Stage 8: Devil's Advocate — adversarial scenarios.

Scenarios are HYPOTHESES. Only those that the model says the document itself
makes mandatory (document_should_define) become finding CANDIDATES; they are
still subject to independent Evidence Validation. The rest are reported as
questions for clarification and never counted as defects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from reqmind.core.exceptions import LLMAuthError, LLMError
from reqmind.core.models import (
    SEVERITY_ORDER,
    Confidence,
    Evidence,
    Finding,
    FindingStage,
    Hypothesis,
    Requirement,
    Severity,
    StageReport,
    StageState,
)
from reqmind.core.schemas import AdversarialResponse
from reqmind.llm import prompts
from reqmind.llm.provider import LLMProvider

BATCH_SIZE = 12


@dataclass
class AdversarialOutcome:
    hypotheses: List[Hypothesis]
    findings: List[Finding]
    stage: StageReport


def adversarial_review(reqs: List[Requirement], provider: Optional[LLMProvider]) -> AdversarialOutcome:
    if provider is None:
        return AdversarialOutcome([], [], StageReport(name="Devil's Advocate", state=StageState.SKIPPED,
                                                      detail="LLM отключён (offline)"))
    index = {r.internal_id: r for r in reqs}
    hyps: List[Hypothesis] = []
    findings: List[Finding] = []
    failed, errors = 0, []
    calls_before = provider.calls
    batches = [reqs[i:i + BATCH_SIZE] for i in range(0, len(reqs), BATCH_SIZE)]
    for batch in batches:
        payload = [{"id": r.internal_id, "original_id": r.original_id or "", "type": r.category.value,
                    "text": r.text, "context": r.context[:300]} for r in batch]
        try:
            resp = provider.generate("adversarial", prompts.ADVERSARIAL_SYSTEM,
                                     prompts.adversarial_prompt(payload), AdversarialResponse)
        except LLMAuthError:
            raise
        except LLMError as exc:
            failed += 1
            errors.append(str(exc))
            continue
        per_req: dict = {}
        for sc in resp.scenarios:
            if sc.requirement_id not in index:
                continue
            per_req[sc.requirement_id] = per_req.get(sc.requirement_id, 0) + 1
            if per_req[sc.requirement_id] > 2:
                continue
            h = Hypothesis(requirement_id=sc.requirement_id, scenario=sc.scenario, question=sc.question,
                           quote=sc.quote, interpretations=sc.interpretations[:4])
            if sc.document_should_define:
                key = f"ADV-{len(findings) + 1:03d}"
                severity = sc.proposed_severity
                if SEVERITY_ORDER[severity] < SEVERITY_ORDER[Severity.MEDIUM]:
                    severity = Severity.MEDIUM  # an unanswered scenario is a gap, not a blocker by itself
                findings.append(Finding(
                    stage=FindingStage.ADVERSARIAL,
                    requirement_ids=[sc.requirement_id],
                    evidence=[Evidence(requirement_id=sc.requirement_id, quote=sc.quote)],
                    problem_type=f"Неопределённое поведение: {sc.scenario[:120]}",
                    criterion=sc.proposed_criterion,
                    explanation=f"{sc.question} Возможные трактовки: " + "; ".join(sc.interpretations[:4])
                                + f". Обоснование: {sc.justification}",
                    impact="Разработчики и тестировщики могут реализовать и проверить разное поведение в этом сценарии.",
                    recommendation="Явно описать ожидаемое поведение системы в указанном сценарии.",
                    severity=severity,
                    confidence=Confidence.MEDIUM,
                    draft_key=key,
                ))
                h.outcome, h.finding_ref = "PROMOTED", key
            hyps.append(h)
    if failed == len(batches):
        state = StageState.FAILED
    elif failed:
        state = StageState.DEGRADED
    else:
        state = StageState.OK
    detail = f"сценариев: {len(hyps)}, кандидатов в замечания: {len(findings)}"
    if errors:
        detail += "; ошибки: " + "; ".join(errors)[:300]
    return AdversarialOutcome(hyps, findings, StageReport(name="Devil's Advocate", state=state, detail=detail,
                                                          llm_calls=provider.calls - calls_before))
