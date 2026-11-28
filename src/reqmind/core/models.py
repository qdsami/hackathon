"""Domain models of ReqMind AI (document, requirements, findings, audit result)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ----------------------------------------------------------------------------
# Enums
# ----------------------------------------------------------------------------
class SourceKind(str, Enum):
    TEXT = "text"  # regular text extraction
    OCR = "ocr"  # recognised from an image — lower trust


class BlockKind(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE_ROW = "table_row"


class SegmentCategory(str, Enum):
    FUNCTIONAL = "FUNCTIONAL"
    NON_FUNCTIONAL = "NON_FUNCTIONAL"
    BUSINESS_RULE = "BUSINESS_RULE"
    CONSTRAINT = "CONSTRAINT"
    INTERFACE = "INTERFACE"  # API / integration contract
    DATA = "DATA"  # data requirements
    ACCEPTANCE = "ACCEPTANCE"  # acceptance criterion / test condition stated in the document
    DEFINITION = "DEFINITION"
    EXPLANATION = "EXPLANATION"
    EXAMPLE = "EXAMPLE"
    DESCRIPTION = "DESCRIPTION"
    HEADING = "HEADING"
    OTHER = "OTHER"


REQUIREMENT_CATEGORIES = {
    SegmentCategory.FUNCTIONAL,
    SegmentCategory.NON_FUNCTIONAL,
    SegmentCategory.BUSINESS_RULE,
    SegmentCategory.CONSTRAINT,
    SegmentCategory.INTERFACE,
    SegmentCategory.DATA,
    SegmentCategory.ACCEPTANCE,
}

CATEGORY_RU = {
    SegmentCategory.FUNCTIONAL: "Функциональное",
    SegmentCategory.NON_FUNCTIONAL: "Нефункциональное",
    SegmentCategory.BUSINESS_RULE: "Бизнес-правило",
    SegmentCategory.CONSTRAINT: "Ограничение",
    SegmentCategory.INTERFACE: "Интерфейс / API",
    SegmentCategory.DATA: "Требование к данным",
    SegmentCategory.ACCEPTANCE: "Критерий приёмки",
    SegmentCategory.DEFINITION: "Определение",
    SegmentCategory.EXPLANATION: "Пояснение",
    SegmentCategory.EXAMPLE: "Пример",
    SegmentCategory.DESCRIPTION: "Описательный текст",
    SegmentCategory.HEADING: "Заголовок",
    SegmentCategory.OTHER: "Прочее",
}


class Criterion(str, Enum):
    UNAMBIGUOUS = "UNAMBIGUOUS"
    COMPLETE = "COMPLETE"
    SINGULAR = "SINGULAR"  # atomic
    VERIFIABLE = "VERIFIABLE"
    FEASIBLE = "FEASIBLE"
    NECESSARY = "NECESSARY"
    SPECIFIC = "SPECIFIC"
    TERMINOLOGY = "TERMINOLOGY"
    IMPLEMENTATION_FREE = "IMPLEMENTATION_FREE"  # ISO 29148 "appropriate": no unnecessary design decisions
    # set-level criteria
    CONSISTENT = "CONSISTENT"
    NON_REDUNDANT = "NON_REDUNDANT"
    TRACEABLE = "TRACEABLE"


INDIVIDUAL_CRITERIA = [
    Criterion.UNAMBIGUOUS,
    Criterion.COMPLETE,
    Criterion.SINGULAR,
    Criterion.VERIFIABLE,
    Criterion.FEASIBLE,
    Criterion.NECESSARY,
    Criterion.SPECIFIC,
    Criterion.TERMINOLOGY,
    Criterion.IMPLEMENTATION_FREE,
]

CRITERION_RU = {
    Criterion.UNAMBIGUOUS: "Однозначность",
    Criterion.COMPLETE: "Полнота",
    Criterion.SINGULAR: "Атомарность",
    Criterion.VERIFIABLE: "Проверяемость",
    Criterion.FEASIBLE: "Реализуемость",
    Criterion.NECESSARY: "Необходимость",
    Criterion.SPECIFIC: "Конкретность",
    Criterion.TERMINOLOGY: "Терминология",
    Criterion.IMPLEMENTATION_FREE: "Отсутствие лишних проектных решений",
    Criterion.CONSISTENT: "Согласованность набора требований",
    Criterion.NON_REDUNDANT: "Отсутствие избыточности (дублирования)",
    Criterion.TRACEABLE: "Корректность ссылок и идентификаторов",
}


class AssessmentVerdict(str, Enum):
    PASS = "PASS"
    ISSUE = "ISSUE"
    UNCERTAIN = "UNCERTAIN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


VERDICT_RU = {
    AssessmentVerdict.PASS: "соответствует",
    AssessmentVerdict.ISSUE: "есть замечание",
    AssessmentVerdict.UNCERTAIN: "требует уточнения",
    AssessmentVerdict.NOT_APPLICABLE: "не применимо",
}


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


SEVERITY_ORDER = {Severity.CRITICAL: 0, Severity.HIGH: 1, Severity.MEDIUM: 2, Severity.LOW: 3}


class Confidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


CONFIDENCE_ORDER = {Confidence.HIGH: 0, Confidence.MEDIUM: 1, Confidence.LOW: 2}


class EvidenceStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    REJECTED = "REJECTED"


EVIDENCE_ORDER = {EvidenceStatus.CONFIRMED: 0, EvidenceStatus.NEEDS_REVIEW: 1, EvidenceStatus.REJECTED: 2}


class FindingStage(str, Enum):
    STRUCTURE = "STRUCTURE"  # deterministic checks of IDs / references
    LEXICAL = "LEXICAL"  # deterministic vague-wording checks
    INDIVIDUAL = "INDIVIDUAL"  # LLM audit of single requirement
    CROSS = "CROSS"  # ReqGraph: set-level analysis
    ADVERSARIAL = "ADVERSARIAL"  # Devil's Advocate
    DOCUMENT = "DOCUMENT"  # deterministic document-level completeness (placeholders, empty sections)


STAGE_RU = {
    FindingStage.STRUCTURE: "Структурная проверка (программная)",
    FindingStage.LEXICAL: "Лексическая проверка (программная)",
    FindingStage.INDIVIDUAL: "Индивидуальный аудит",
    FindingStage.CROSS: "ReqGraph — проверка набора",
    FindingStage.ADVERSARIAL: "Devil's Advocate",
    FindingStage.DOCUMENT: "Полнота документа (программная)",
}


class CrossKind(str, Enum):
    CONTRADICTION = "CONTRADICTION"
    DUPLICATE = "DUPLICATE"
    NUMERIC_CONFLICT = "NUMERIC_CONFLICT"
    BUSINESS_RULE_INCONSISTENCY = "BUSINESS_RULE_INCONSISTENCY"
    UNDEFINED_DEPENDENCY = "UNDEFINED_DEPENDENCY"
    LOGIC_INCONSISTENCY = "LOGIC_INCONSISTENCY"
    TERM_INCONSISTENCY = "TERM_INCONSISTENCY"
    BROKEN_REFERENCE = "BROKEN_REFERENCE"
    MISSING_FLOW = "MISSING_FLOW"  # a step of a requirement chain has no defined outcome / transition


CROSS_KIND_RU = {
    CrossKind.CONTRADICTION: "Противоречие",
    CrossKind.DUPLICATE: "Дублирование",
    CrossKind.NUMERIC_CONFLICT: "Конфликт числовых значений",
    CrossKind.BUSINESS_RULE_INCONSISTENCY: "Несогласованные бизнес-правила",
    CrossKind.UNDEFINED_DEPENDENCY: "Неопределённая зависимость",
    CrossKind.LOGIC_INCONSISTENCY: "Логическая несогласованность",
    CrossKind.TERM_INCONSISTENCY: "Несогласованная терминология",
    CrossKind.BROKEN_REFERENCE: "Ссылка на отсутствующее требование",
    CrossKind.MISSING_FLOW: "Неописанный исход в цепочке требований",
}

CROSS_KIND_CRITERION = {
    CrossKind.CONTRADICTION: Criterion.CONSISTENT,
    CrossKind.DUPLICATE: Criterion.NON_REDUNDANT,
    CrossKind.NUMERIC_CONFLICT: Criterion.CONSISTENT,
    CrossKind.BUSINESS_RULE_INCONSISTENCY: Criterion.CONSISTENT,
    CrossKind.UNDEFINED_DEPENDENCY: Criterion.COMPLETE,
    CrossKind.LOGIC_INCONSISTENCY: Criterion.CONSISTENT,
    CrossKind.TERM_INCONSISTENCY: Criterion.TERMINOLOGY,
    CrossKind.BROKEN_REFERENCE: Criterion.TRACEABLE,
    CrossKind.MISSING_FLOW: Criterion.COMPLETE,
}


class RelationKind(str, Enum):
    REFERENCES = "REFERENCES"  # explicit textual reference (deterministic)
    DEPENDS_ON = "DEPENDS_ON"
    REFINES = "REFINES"
    CONFLICTS_WITH = "CONFLICTS_WITH"
    DUPLICATES = "DUPLICATES"
    RELATED = "RELATED"
    VERIFIES = "VERIFIES"  # acceptance criterion -> requirement it checks


class SetCharacteristic(str, Enum):
    """Characteristics of the requirement SET (ISO/IEC/IEEE 29148 5.2.6, IEEE 830 4.3)."""

    COMPLETE = "COMPLETE"
    CONSISTENT = "CONSISTENT"
    FEASIBLE = "FEASIBLE"
    COMPREHENSIBLE = "COMPREHENSIBLE"
    VALIDATABLE = "VALIDATABLE"
    RANKED = "RANKED"
    MODIFIABLE = "MODIFIABLE"
    TRACEABLE = "TRACEABLE"


SET_CHARACTERISTIC_RU = {
    SetCharacteristic.COMPLETE: "Полнота набора (нет пропусков и TBD)",
    SetCharacteristic.CONSISTENT: "Согласованность (нет противоречий)",
    SetCharacteristic.FEASIBLE: "Реализуемость набора в целом",
    SetCharacteristic.COMPREHENSIBLE: "Понятность набора",
    SetCharacteristic.VALIDATABLE: "Возможность валидации (проверки заказчиком)",
    SetCharacteristic.RANKED: "Ранжирование по важности / стабильности",
    SetCharacteristic.MODIFIABLE: "Модифицируемость (структура, отсутствие избыточности)",
    SetCharacteristic.TRACEABLE: "Трассируемость (ID, ссылки, связи)",
}


class StageState(str, Enum):
    OK = "OK"
    DEGRADED = "DEGRADED"  # finished, but part of the work used a fallback
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class ReadinessStatus(str, Enum):
    READY = "READY"
    READY_WITH_RESERVATIONS = "READY WITH RESERVATIONS"
    NOT_READY = "NOT READY"
    INCOMPLETE_ANALYSIS = "INCOMPLETE ANALYSIS"


# ----------------------------------------------------------------------------
# Document
# ----------------------------------------------------------------------------
class Locator(BaseModel):
    """Where a piece of text lives in the source document."""

    source_kind: SourceKind = SourceKind.TEXT
    page: Optional[int] = None  # 1-based (PDF)
    line_start: Optional[int] = None  # 1-based; for PDF — line on the page
    line_end: Optional[int] = None
    paragraph: Optional[int] = None  # 1-based (DOCX body paragraphs)
    table: Optional[int] = None  # 1-based (DOCX tables)
    row: Optional[int] = None  # 1-based
    section: Optional[str] = None  # nearest heading

    def human(self) -> str:
        parts: List[str] = []
        if self.page is not None:
            parts.append(f"Страница {self.page}")
        if self.table is not None:
            parts.append(f"таблица {self.table}, строка {self.row}")
        elif self.paragraph is not None:
            parts.append(f"абзац {self.paragraph}")
        if self.line_start is not None:
            if self.line_end and self.line_end != self.line_start:
                parts.append(f"строки {self.line_start}–{self.line_end}")
            else:
                parts.append(f"строка {self.line_start}")
        if self.section:
            parts.append(f"раздел «{self.section}»")
        if self.source_kind == SourceKind.OCR:
            parts.append("текст получен через OCR")
        text = ", ".join(parts) or "расположение не определено"
        return text[0].upper() + text[1:]


class SourceBlock(BaseModel):
    block_id: str  # B-0001
    kind: BlockKind
    text: str  # exact text as extracted
    locator: Locator


class PageInfo(BaseModel):
    number: int
    source_kind: Optional[SourceKind] = None  # None = unreadable
    chars: int = 0


class Document(BaseModel):
    path: str
    name: str
    format: str  # pdf / docx / txt / md
    sha256: str
    size_bytes: int
    blocks: List[SourceBlock] = Field(default_factory=list)
    pages: List[PageInfo] = Field(default_factory=list)  # PDF only
    warnings: List[str] = Field(default_factory=list)

    @property
    def unreadable_pages(self) -> List[int]:
        return [p.number for p in self.pages if p.source_kind is None]

    @property
    def ocr_pages(self) -> List[int]:
        return [p.number for p in self.pages if p.source_kind == SourceKind.OCR]

    def full_text(self) -> str:
        return "\n".join(b.text for b in self.blocks)

    def block(self, block_id: str) -> Optional[SourceBlock]:
        for b in self.blocks:
            if b.block_id == block_id:
                return b
        return None


# ----------------------------------------------------------------------------
# Requirements
# ----------------------------------------------------------------------------
class Requirement(BaseModel):
    internal_id: str  # REQ-AI-001
    original_id: Optional[str] = None  # as written in the document
    category: SegmentCategory
    text: str  # exact wording from the document
    locator: Locator
    block_id: str
    context: str = ""  # section path / surrounding text helpful for understanding
    classified_by: str = "llm"  # llm | heuristic
    notes: List[str] = Field(default_factory=list)

    @property
    def display_id(self) -> str:
        return f"{self.internal_id} ({self.original_id})" if self.original_id else self.internal_id


class NonRequirementSegment(BaseModel):
    block_id: str
    category: SegmentCategory
    text: str
    locator: Locator


class CriterionResult(BaseModel):
    criterion: Criterion
    verdict: AssessmentVerdict
    comment: str = ""


class RequirementAudit(BaseModel):
    requirement_id: str
    results: List[CriterionResult] = Field(default_factory=list)
    overall: str = ""
    audited: bool = True  # False if the LLM stage failed for this requirement


# ----------------------------------------------------------------------------
# Findings
# ----------------------------------------------------------------------------
class Evidence(BaseModel):
    requirement_id: str = ""  # internal id; empty when the quote is from a non-requirement fragment
    block_id: Optional[str] = None  # document fragment (for document-level findings)
    quote: str
    locator: Optional[Locator] = None
    quote_found: Optional[bool] = None  # filled by programmatic validation
    match_kind: str = ""  # exact | normalized | fuzzy | none


class ValidationCheck(BaseModel):
    name: str
    passed: bool
    detail: str = ""


class Finding(BaseModel):
    finding_id: str = ""  # F-001, assigned after validation
    stage: FindingStage
    requirement_ids: List[str]
    evidence: List[Evidence]
    problem_type: str
    criterion: Criterion
    explanation: str
    impact: str
    recommendation: str
    severity: Severity
    confidence: Confidence
    evidence_status: EvidenceStatus = EvidenceStatus.NEEDS_REVIEW
    cross_kind: Optional[CrossKind] = None
    context_analysis: str = ""
    checks: List[ValidationCheck] = Field(default_factory=list)
    validation_notes: List[str] = Field(default_factory=list)
    duplicate_of: Optional[str] = None
    draft_key: str = ""  # temporary key before final numbering


class Hypothesis(BaseModel):
    """Devil's Advocate scenario that is NOT a proven defect."""

    requirement_id: str
    scenario: str
    question: str
    quote: str = ""
    interpretations: List[str] = Field(default_factory=list)
    outcome: str = "QUESTION"  # QUESTION | PROMOTED (became a finding candidate)
    finding_ref: Optional[str] = None


class Relation(BaseModel):
    source: str
    target: str
    kind: RelationKind
    evidence: str = ""
    origin: str = "deterministic"  # deterministic | llm
    explicit: bool = True  # False: the link is implied by meaning, not written in the document


class ReviewedPair(BaseModel):
    """Pairs that looked conflicting but were judged to be in different contexts."""

    requirement_ids: List[str]
    reason: str


class SecurityNote(BaseModel):
    block_id: str
    locator: Locator
    text: str
    note: str


class RequirementChain(BaseModel):
    name: str
    steps: List[str]  # internal requirement ids in order
    basis: str = ""  # which part of the document describes the flow (BPMN, sequence, text)


class SetAssessment(BaseModel):
    characteristic: SetCharacteristic
    verdict: AssessmentVerdict
    comment: str = ""
    refs: List[str] = Field(default_factory=list)  # requirement ids / finding ids


class CoverageItem(BaseModel):
    requirement_id: str
    verified_by: List[str] = Field(default_factory=list)  # acceptance-criterion requirement ids


class GraphSummary(BaseModel):
    nodes: int = 0
    edges: int = 0
    relations: List[Relation] = Field(default_factory=list)
    isolated: List[str] = Field(default_factory=list)
    components: int = 0
    candidate_pairs: List[List[str]] = Field(default_factory=list)
    reviewed_non_conflicts: List[ReviewedPair] = Field(default_factory=list)
    chains: List[RequirementChain] = Field(default_factory=list)
    set_assessment: List[SetAssessment] = Field(default_factory=list)
    coverage: List[CoverageItem] = Field(default_factory=list)


class StageReport(BaseModel):
    name: str
    state: StageState
    detail: str = ""
    llm_calls: int = 0


class RunInfo(BaseModel):
    project: str = "ReqMind AI"
    version: str
    prompt_version: str
    started_at: datetime
    finished_at: Optional[datetime] = None
    git_commit: Optional[str] = None
    provider: str
    model: str
    temperature: float = 0.0
    offline: bool = False
    cache_hits: int = 0
    usage: Dict[str, Dict[str, int]] = Field(default_factory=dict)  # tokens per model
    cost_estimate_usd: Optional[float] = None
    cost_note: str = ""
    criteria_basis: str = (
        "Адаптированный набор критериев на основе ISO/IEC/IEEE 29148:2018 (п. 5.2.5, 5.2.6) "
        "и IEEE 830-1998 (п. 4.3). Это не сертификационная проверка на соответствие стандартам."
    )


class AuditResult(BaseModel):
    run: RunInfo
    document: Document
    source_unchanged: Optional[bool] = None
    requirements: List[Requirement] = Field(default_factory=list)
    non_requirements: List[NonRequirementSegment] = Field(default_factory=list)
    audits: List[RequirementAudit] = Field(default_factory=list)
    findings: List[Finding] = Field(default_factory=list)
    hypotheses: List[Hypothesis] = Field(default_factory=list)
    graph: GraphSummary = Field(default_factory=GraphSummary)
    security_notes: List[SecurityNote] = Field(default_factory=list)
    id_issues: List[str] = Field(default_factory=list)
    stages: List[StageReport] = Field(default_factory=list)
    readiness: ReadinessStatus = ReadinessStatus.INCOMPLETE_ANALYSIS
    readiness_reason: str = ""

    # convenience -----------------------------------------------------------
    def by_status(self, status: EvidenceStatus) -> List[Finding]:
        return [f for f in self.findings if f.evidence_status == status]

    @property
    def confirmed(self) -> List[Finding]:
        return self.by_status(EvidenceStatus.CONFIRMED)

    def requirement(self, internal_id: str) -> Optional[Requirement]:
        for r in self.requirements:
            if r.internal_id == internal_id:
                return r
        return None
