"""Small Markdown helpers and fixed texts of the report."""

from __future__ import annotations

from reqmind.core.models import EvidenceStatus, ReadinessStatus, StageState

READINESS_RU = {
    ReadinessStatus.READY: "Существенные подтверждённые дефекты не обнаружены",
    ReadinessStatus.READY_WITH_RESERVATIONS: "Документ можно использовать с учётом выявленных ограничений",
    ReadinessStatus.NOT_READY: "Обнаружены дефекты, которые существенно мешают разработке или тестированию",
    ReadinessStatus.INCOMPLETE_ANALYSIS: "Анализ документа завершён не полностью",
}

STAGE_STATE_RU = {
    StageState.OK: "✅ выполнен",
    StageState.DEGRADED: "⚠️ выполнен частично",
    StageState.FAILED: "❌ ошибка",
    StageState.SKIPPED: "⏭️ пропущен",
}

STATUS_RU = {
    EvidenceStatus.CONFIRMED: "CONFIRMED — нарушение подтверждено",
    EvidenceStatus.NEEDS_REVIEW: "NEEDS_REVIEW — требуется ручная проверка",
    EvidenceStatus.REJECTED: "REJECTED — не подтверждено",
}

METHODOLOGY = """\
**Основа критериев.** Используется адаптированный набор проверочных вопросов, составленный на основе характеристик
качества требований из ISO/IEC/IEEE 29148:2018 (п. 5.2.5 — характеристики отдельного требования, п. 5.2.6 —
характеристики набора требований) и IEEE 830-1998 (п. 4.3). Формулировки вопросов — собственные; тексты
стандартов не воспроизводятся. Отчёт **не является сертификационной проверкой** соответствия стандартам.

**Принцип EvidenceFirst.** Подтверждённым (CONFIRMED) считается только замечание, у которого цитата программно
найдена в тексте указанного требования, все обязательные поля заполнены, ID и расположение существуют, а независимый
валидатор подтвердил, что цитата доказывает нарушение без потери контекста. Замечания NEEDS_REVIEW и гипотезы
Devil's Advocate не входят в статистику дефектов.

**Ограничения.** Анализ выполняется языковой моделью и программными правилами; модель может пропустить дефект или
ошибиться в оценке. Отсутствие найденных проблем не доказывает идеальное качество документа. Результаты по тексту,
полученному через OCR, требуют ручной сверки с оригиналом. Исходный документ не изменялся."""


def cell(text: object, limit: int = 0) -> str:
    s = "" if text is None else str(text)
    s = s.replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()
    if limit and len(s) > limit:
        s = s[: limit - 1].rstrip() + "…"
    return s or "—"


def blockquote(text: str) -> str:
    return "\n".join("> " + line if line.strip() else ">" for line in (text or "").splitlines() or [""])
