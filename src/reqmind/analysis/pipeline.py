"""The ReqMind AI pipeline: one sequential process, eight visible steps."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

from reqmind import PROMPT_VERSION, __version__
from reqmind.analysis.adversarial_reviewer import adversarial_review
from reqmind.analysis.evidence_validator import validate_findings
from reqmind.analysis.extractor import extract_requirements
from reqmind.analysis.graph_builder import build_graph
from reqmind.analysis.requirement_auditor import audit_requirements
from reqmind.analysis.rule_checks import document_findings
from reqmind.core.models import (
    EVIDENCE_ORDER,
    SEVERITY_ORDER,
    AuditResult,
    Document,
    EvidenceStatus,
    Finding,
    ReadinessStatus,
    RunInfo,
    Severity,
    StageReport,
    StageState,
)
from reqmind.ingestion.loader import load_document, sha256_of
from reqmind.llm.provider import LLMProvider

STEPS = [
    "Loading document...",
    "Extracting text...",
    "Identifying requirements...",
    "Individual audit...",
    "Building requirement graph...",
    "Adversarial review...",
    "Validating evidence...",
    "Generating report...",
]

Progress = Callable[[int, int, str], None]


def git_commit() -> Optional[str]:
    root = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:  # noqa: BLE001 — git not installed / not a repo
        pass
    head = root / ".git" / "HEAD"
    try:
        ref = head.read_text(encoding="utf-8").strip()
        if ref.startswith("ref:"):
            ref_file = root / ".git" / ref.split(" ", 1)[1]
            return ref_file.read_text(encoding="utf-8").strip()[:7]
        return ref[:7]
    except OSError:
        return None


def decide_readiness(result: AuditResult) -> None:
    problems: List[str] = []
    for s in result.stages:
        if s.state in (StageState.FAILED, StageState.SKIPPED):
            problems.append(f"этап «{s.name}»: {s.state.value}")
    if result.document.unreadable_pages:
        problems.append("не прочитаны страницы: " + ", ".join(map(str, result.document.unreadable_pages)))
    not_audited = [a.requirement_id for a in result.audits if not a.audited]
    if not_audited and not result.run.offline:
        problems.append(f"не проверено LLM требований: {len(not_audited)}")
    if not result.requirements:
        problems.append("в документе не найдено ни одного требования")
    if problems:
        result.readiness = ReadinessStatus.INCOMPLETE_ANALYSIS
        result.readiness_reason = "Анализ завершён не полностью: " + "; ".join(problems) + "."
        return
    conf = result.confirmed
    crit = sum(1 for f in conf if f.severity == Severity.CRITICAL)
    high = sum(1 for f in conf if f.severity == Severity.HIGH)
    med = sum(1 for f in conf if f.severity == Severity.MEDIUM)
    if crit or high >= 3:
        result.readiness = ReadinessStatus.NOT_READY
        result.readiness_reason = (f"Подтверждено CRITICAL: {crit}, HIGH: {high}. Правило: ≥1 CRITICAL или ≥3 HIGH "
                                   "→ документ существенно мешает разработке или тестированию.")
    elif high or med:
        result.readiness = ReadinessStatus.READY_WITH_RESERVATIONS
        result.readiness_reason = f"Подтверждено HIGH: {high}, MEDIUM: {med}, CRITICAL нет."
    else:
        result.readiness = ReadinessStatus.READY
        result.readiness_reason = ("Существенные подтверждённые дефекты не обнаружены (возможны только LOW). Это не "
                                   "доказывает идеальное качество документа.")


def _number_findings(findings: List[Finding], order: dict) -> None:
    def key(f: Finding):
        first_req = min((order.get(i, 10 ** 6) for i in f.requirement_ids), default=10 ** 6)
        return (EVIDENCE_ORDER[f.evidence_status], SEVERITY_ORDER[f.severity], first_req)

    findings.sort(key=key)
    mapping = {}
    for n, f in enumerate(findings, start=1):
        f.finding_id = f"F-{n:03d}"
        mapping[f.draft_key] = f.finding_id
    for f in findings:
        if f.duplicate_of:
            f.duplicate_of = mapping.get(f.duplicate_of, f.duplicate_of)
        f.validation_notes = [_replace_keys(n, mapping) for n in f.validation_notes]


def _replace_keys(text: str, mapping: dict) -> str:
    for k, v in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
        if k:
            text = text.replace(k, v)
    return text


def run_pipeline(input_path: str, provider: Optional[LLMProvider], model_label: str,
                 provider_label: str, ocr: bool = True, progress: Optional[Progress] = None,
                 temperature: float = 0.0) -> AuditResult:
    total = len(STEPS)

    def step(i: int) -> None:
        if progress:
            progress(i, total, STEPS[i - 1])

    started = datetime.now(timezone.utc).astimezone()
    step(1)
    step(2)
    doc: Document = load_document(input_path, ocr=ocr)
    stages: List[StageReport] = []
    pages_ok = sum(1 for p in doc.pages if p.source_kind is not None)
    stages.append(StageReport(
        name="Загрузка и извлечение текста",
        state=StageState.DEGRADED if doc.unreadable_pages or doc.ocr_pages else StageState.OK,
        detail=(f"формат {doc.format.upper()}, блоков текста: {len(doc.blocks)}"
                + (f", страниц: {pages_ok}/{len(doc.pages)}" if doc.pages else "")
                + (f", OCR-страницы: {doc.ocr_pages}" if doc.ocr_pages else "")
                + (f", нечитаемые страницы: {doc.unreadable_pages}" if doc.unreadable_pages else "")),
    ))

    run = RunInfo(version=__version__, prompt_version=PROMPT_VERSION, started_at=started,
                  git_commit=git_commit(), provider=provider_label, model=model_label,
                  temperature=temperature, offline=provider is None)
    result = AuditResult(run=run, document=doc)

    step(3)
    ext = extract_requirements(doc, provider)
    stages.append(ext.stage)
    doc.warnings.extend(ext.warnings)
    result.requirements, result.non_requirements = ext.requirements, ext.non_requirements
    result.security_notes, result.id_issues = ext.security_notes, ext.id_issues

    findings: List[Finding] = []
    if result.requirements:
        step(4)
        aud = audit_requirements(result.requirements, provider, ext.glossary)
        stages.append(aud.stage)
        result.audits = aud.audits
        findings.extend(aud.findings)

        step(5)
        gr = build_graph(result.requirements, provider, doc)
        stages.append(gr.stage)
        result.graph = gr.summary
        findings.extend(gr.findings)
        block_to_req = {r.block_id: r.internal_id for r in result.requirements}
        findings.extend(document_findings(doc, block_to_req))

        step(6)
        adv = adversarial_review(result.requirements, provider)
        stages.append(adv.stage)
        result.hypotheses = (gr.hypotheses or []) + adv.hypotheses
        findings.extend(adv.findings)

        step(7)
        val = validate_findings(findings, result.requirements, doc, provider)
        stages.append(val.stage)
        order = {r.internal_id: n for n, r in enumerate(result.requirements)}
        _number_findings(val.findings, order)
        key_to_id = {f.draft_key: f.finding_id for f in val.findings}
        status_by_key = {f.draft_key: f.evidence_status for f in val.findings}
        for h in result.hypotheses:
            if h.finding_ref:
                if status_by_key.get(h.finding_ref) == EvidenceStatus.REJECTED:
                    h.outcome = "QUESTION"
                h.finding_ref = key_to_id.get(h.finding_ref, h.finding_ref)
        result.findings = val.findings
    else:
        for name in ("Индивидуальный аудит", "ReqGraph — связи и проверка набора", "Devil's Advocate",
                     "Evidence Validation"):
            stages.append(StageReport(name=name, state=StageState.SKIPPED, detail="требования не найдены"))

    result.stages = stages
    step(8)
    try:
        result.source_unchanged = sha256_of(Path(doc.path)) == doc.sha256
    except OSError:
        result.source_unchanged = None
    result.run.finished_at = datetime.now(timezone.utc).astimezone()
    decide_readiness(result)
    return result
