"""Builds the Russian Markdown report and the machine-readable JSON."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from reqmind.core.models import (
    CATEGORY_RU,
    CRITERION_RU,
    SEVERITY_ORDER,
    STAGE_RU,
    VERDICT_RU,
    AssessmentVerdict,
    AuditResult,
    Criterion,
    CrossKind,
    SET_CHARACTERISTIC_RU,
    EvidenceStatus,
    Finding,
    FindingStage,
    ReadinessStatus,
    SegmentCategory,
    Severity,
)
from reqmind.reporting.templates import METHODOLOGY, READINESS_RU, STAGE_STATE_RU, STATUS_RU, blockquote, cell
from reqmind.utils.logging import redact
from reqmind.utils.text_utils import shorten

DEV_BLOCKING = {Criterion.COMPLETE, Criterion.UNAMBIGUOUS, Criterion.FEASIBLE, Criterion.CONSISTENT,
                Criterion.TRACEABLE, Criterion.SINGULAR, Criterion.NECESSARY, Criterion.TERMINOLOGY,
                Criterion.NON_REDUNDANT}
TEST_BLOCKING = {Criterion.VERIFIABLE, Criterion.SPECIFIC}


# ----------------------------------------------------------------------------
def summary(result: AuditResult) -> Dict[str, object]:
    reqs = result.requirements
    conf = result.confirmed
    sev = Counter(f.severity for f in conf)
    rejected = result.by_status(EvidenceStatus.REJECTED)
    return {
        "requirements_total": len(reqs),
        "functional": sum(1 for r in reqs if r.category == SegmentCategory.FUNCTIONAL),
        "non_functional": sum(1 for r in reqs if r.category == SegmentCategory.NON_FUNCTIONAL),
        "business_rules": sum(1 for r in reqs if r.category == SegmentCategory.BUSINESS_RULE),
        "constraints": sum(1 for r in reqs if r.category == SegmentCategory.CONSTRAINT),
        "without_original_id": sum(1 for r in reqs if not r.original_id),
        "confirmed_findings": len(conf),
        "critical": sev.get(Severity.CRITICAL, 0),
        "high": sev.get(Severity.HIGH, 0),
        "medium": sev.get(Severity.MEDIUM, 0),
        "low": sev.get(Severity.LOW, 0),
        "needs_review": len(result.by_status(EvidenceStatus.NEEDS_REVIEW)),
        "rejected": len(rejected),
        "rejected_duplicates": sum(1 for f in rejected if f.duplicate_of),
        "hypotheses_questions": sum(1 for h in result.hypotheses if h.outcome == "QUESTION"),
        "readiness": result.readiness.value,
        "coverage_targets": len(result.graph.coverage),
        "coverage_verified": sum(1 for c in result.graph.coverage if c.verified_by),
        "chains": len(result.graph.chains),
        "findings_traceable": sum(1 for f in result.findings if f.evidence and all(e.locator for e in f.evidence)),
        "pages_total": len(result.document.pages),
        "pages_processed": sum(1 for p in result.document.pages if p.source_kind is not None),
    }


def fix_priorities(result: AuditResult) -> List[Tuple[str, List[Finding]]]:
    conf = result.confirmed
    before_dev = [f for f in conf if f.severity == Severity.CRITICAL
                  or (f.severity == Severity.HIGH and f.criterion not in TEST_BLOCKING)
                  or (f.severity == Severity.MEDIUM and f.criterion in {Criterion.CONSISTENT, Criterion.TRACEABLE})]
    before_test = [f for f in conf if f not in before_dev and f.severity in (Severity.HIGH, Severity.MEDIUM)
                   and f.criterion in TEST_BLOCKING]
    clarify = [f for f in conf if f not in before_dev and f not in before_test and f.severity != Severity.LOW]
    clarify += result.by_status(EvidenceStatus.NEEDS_REVIEW)
    rec = [f for f in conf if f.severity == Severity.LOW]
    return [
        ("Исправить до начала разработки", before_dev),
        ("Исправить до тестирования", before_test),
        ("Желательно уточнить (включая замечания NEEDS_REVIEW)", clarify),
        ("Можно оставить как рекомендацию", rec),
    ]


# ----------------------------------------------------------------------------
class MarkdownReport:
    def __init__(self, result: AuditResult) -> None:
        self.r = result
        self.lines: List[str] = []
        self.req_index = {q.internal_id: q for q in result.requirements}

    def w(self, *lines: str) -> None:
        self.lines.extend(lines)

    def rid(self, internal_id: str) -> str:
        r = self.req_index.get(internal_id)
        return r.display_id if r else internal_id

    def label(self, internal_id: str) -> str:
        """ID plus a short quote when the document has no own number (readable lists)."""
        r = self.req_index.get(internal_id)
        if r is None:
            return internal_id
        if r.original_id:
            return r.display_id
        return f"{r.internal_id} «{shorten(r.text.lstrip('*-|0123456789. '), 45)}»"

    def who(self, f: Finding) -> str:
        if f.requirement_ids:
            return ", ".join(self.label(i) for i in f.requirement_ids)
        locs = [e.locator.human() for e in f.evidence if e.locator]
        return "фрагмент документа" + (f" ({locs[0]})" if locs else "")

    # -- sections -------------------------------------------------------------
    def passport(self) -> None:
        r, d = self.r, self.r.document
        run = r.run
        pages = (f"{sum(1 for p in d.pages if p.source_kind is not None)} из {len(d.pages)}"
                 if d.pages else "не применимо (формат без страниц)")
        self.w("## 1. Паспорт проверки", "",
               "| Параметр | Значение |", "|---|---|",
               f"| Проект | {run.project} |",
               f"| Проверяемый документ | {cell(d.name)} |",
               f"| Формат | {d.format.upper()} |",
               f"| SHA-256 документа | `{d.sha256}` |",
               f"| Дата и время проверки | {run.started_at.strftime('%Y-%m-%d %H:%M:%S %Z')} |",
               f"| Версия агента | тег v{run.version}"
               + (f", коммит {run.git_commit}" if run.git_commit else ", коммит недоступен (git не найден)")
               + f"; версия промптов {run.prompt_version} |",
               f"| LLM-провайдер | {cell(run.provider)} |",
               f"| Модель | {cell(run.model)} |",
               f"| Температура | {run.temperature} |",
               f"| Ответов модели из кэша | {run.cache_hits} (повторный прогон тех же запросов) |",
               f"| Токены (вход / выход, вкл. рассуждения) | {self._tokens()} |",
               f"| Оценка стоимости прогона | {self._cost()} |",
               f"| Режим | {'offline — только программные проверки, LLM-этапы не выполнялись' if run.offline else 'полный (LLM + программные проверки)'} |",
               f"| Статус выполнения анализа | {self._exec_status()} |",
               f"| Успешно обработано страниц | {pages} |",
               f"| Извлечено требований | {len(r.requirements)} |",
               f"| Исходный файл не изменён | {'да (SHA-256 совпадает до и после анализа)' if r.source_unchanged else ('НЕТ — файл изменился во время анализа' if r.source_unchanged is False else 'не удалось проверить')} |",
               "")

    def _tokens(self) -> str:
        u = self.r.run.usage
        if not u:
            return "не использовались" if self.r.run.offline else "нет данных (ответы из кэша или провайдер не сообщил)"
        parts = []
        for model, x in u.items():
            parts.append(f"{model}: {x['input']:,} / {x['output'] + x['thinking']:,} "
                         f"({x['requests']} запр.)".replace(",", " "))
        return "; ".join(parts)

    def _cost(self) -> str:
        run = self.r.run
        if run.cost_estimate_usd is None:
            return f"не рассчитана ({run.cost_note})" if run.cost_note else "—"
        return f"≈ ${run.cost_estimate_usd:.3f} ({run.cost_note})"

    def _exec_status(self) -> str:
        bad = [s for s in self.r.stages if s.state.value in ("FAILED", "SKIPPED")]
        partial = [s for s in self.r.stages if s.state.value == "DEGRADED"]
        if bad:
            return "завершён не полностью (" + ", ".join(f"{s.name}: {s.state.value}" for s in bad) + ")"
        if partial:
            return "завершён, часть этапов выполнена частично"
        return "завершён успешно"

    def overview(self) -> None:
        s = summary(self.r)
        self.w("## 2. Общая сводка", "",
               "| Показатель | Значение |", "|---|---|",
               f"| Всего найдено требований | {s['requirements_total']} |",
               f"| Функциональные | {s['functional']} |",
               f"| Нефункциональные | {s['non_functional']} |",
               f"| Бизнес-правила / ограничения | {s['business_rules']} / {s['constraints']} |",
               f"| Требования без оригинальных ID | {s['without_original_id']} |",
               f"| **Подтверждённые нарушения (CONFIRMED)** | **{s['confirmed_findings']}** |",
               f"| — CRITICAL | {s['critical']} |",
               f"| — HIGH | {s['high']} |",
               f"| — MEDIUM | {s['medium']} |",
               f"| — LOW | {s['low']} |",
               f"| Замечания NEEDS_REVIEW (не входят в число нарушений) | {s['needs_review']} |",
               f"| Отклонённые замечания (REJECTED), из них дубликатов | {s['rejected']} / {s['rejected_duplicates']} |",
               f"| Вопросы для уточнения (гипотезы Devil's Advocate) | {s['hypotheses_questions']} |",
               "")
        self.critical_list()
        self.w(f"### Статус готовности документа: **{self.r.readiness.value}**", "",
               f"{READINESS_RU[self.r.readiness]}. {self.r.readiness_reason}", "",
               "Правило определения статуса: INCOMPLETE ANALYSIS — если какой-либо этап не выполнен или страницы не "
               "прочитаны; NOT READY — ≥1 подтверждённый CRITICAL или ≥3 HIGH; READY WITH RESERVATIONS — есть "
               "подтверждённые HIGH или MEDIUM; READY — только LOW или нарушений нет. Отсутствие найденных ошибок не "
               "доказывает идеальное качество документа.", "")
        self.w("### Ход анализа", "", "| Этап | Состояние | LLM-запросов | Детали |", "|---|---|---|---|")
        for st in self.r.stages:
            self.w(f"| {cell(st.name)} | {STAGE_STATE_RU[st.state]} | {st.llm_calls} | {cell(st.detail, 300)} |")
        self.w("")
        if self.r.document.warnings:
            self.w("**Предупреждения:**", "")
            for wmsg in self.r.document.warnings:
                self.w(f"- {wmsg}")
            self.w("")

    def critical_list(self) -> None:
        conf = self.r.confirmed
        groups = [
            ("Непроверяемые формулировки", lambda f: f.criterion in (Criterion.VERIFIABLE, Criterion.SPECIFIC)),
            ("Противоречивые требования", lambda f: f.criterion == Criterion.CONSISTENT),
            ("Неполные формулировки и пропуски", lambda f: f.criterion == Criterion.COMPLETE),
        ]
        self.w("### Список критичных дефектов", "",
               "Только подтверждённые (CONFIRMED) нарушения; ссылки ведут на блоки замечаний ниже.", "")
        used = set()
        for title, pred in groups:
            items = sorted([f for f in conf if pred(f)], key=lambda f: SEVERITY_ORDER[f.severity])
            self.w(f"**{title}:** " + ("нет." if not items else ""))
            for f in items:
                used.add(f.finding_id)
                self.w(f"- {f.finding_id} [{f.severity.value}] {self.who(f)} — {f.problem_type}")
            self.w("")
        other = [f for f in conf if f.finding_id not in used and f.severity in (Severity.CRITICAL, Severity.HIGH)]
        if other:
            self.w("**Прочие дефекты уровня HIGH/CRITICAL:**")
            for f in other:
                self.w(f"- {f.finding_id} [{f.severity.value}] {self.who(f)} — {f.problem_type}")
            self.w("")

    def id_table(self) -> None:
        self.w("## 3. Как агент нарезал требования (таблица идентификаторов)", "",
               "Если в документе номера не указаны, агент присваивает собственный ID (REQ-AI-xxx); полная цитата "
               "каждого требования приведена в разделе 4.", "",
               "| ID ReqMind AI | Оригинальный ID | Тип | Краткая формулировка | Расположение |",
               "|---|---|---|---|---|")
        for q in self.r.requirements:
            self.w(f"| {q.internal_id} | {cell(q.original_id or 'Отсутствует')} | {CATEGORY_RU[q.category]} | "
                   f"{cell(shorten(q.text, 110))} | {cell(q.locator.human())} |")
        self.w("")
        if self.r.id_issues:
            self.w("**Проблемы идентификаторов:**", "")
            for issue in self.r.id_issues:
                self.w(f"- {issue}")
            self.w("")

    def individual(self) -> None:
        self.w("## 4. Индивидуальная проверка требований", "",
               "Каждое требование оценено по девяти критериям. Ссылки F-xxx ведут на замечания в разделах 5–7.", "")
        findings_by_req: Dict[str, List[Finding]] = {}
        for f in self.r.findings:
            if f.evidence_status == EvidenceStatus.REJECTED:
                continue
            for i in f.requirement_ids:
                findings_by_req.setdefault(i, []).append(f)
        audits = {a.requirement_id: a for a in self.r.audits}
        for q in self.r.requirements:
            self.w(f"### {q.display_id}", "",
                   f"**Тип:** {CATEGORY_RU[q.category]}  ", f"**Расположение:** {q.locator.human()}  ",
                   "**Исходная формулировка:**", "", blockquote(q.text), "")
            a = audits.get(q.internal_id)
            if a and a.audited:
                self.w("| Критерий | Результат | Комментарий |", "|---|---|---|")
                for res in a.results:
                    mark = {"PASS": "✅", "ISSUE": "❌", "UNCERTAIN": "❓", "NOT_APPLICABLE": "➖"}[res.verdict.value]
                    self.w(f"| {CRITERION_RU[res.criterion]} | {mark} {VERDICT_RU[res.verdict]} | {cell(res.comment, 250)} |")
                self.w("")
            else:
                self.w(f"_Оценка по критериям: {a.overall if a else 'не выполнена'}._", "")
            fs = findings_by_req.get(q.internal_id, [])
            if fs:
                self.w("**Обнаруженные проблемы:** " + ", ".join(
                    f"{f.finding_id} [{f.severity.value}, {f.evidence_status.value}] {f.problem_type}" for f in fs), "")
            else:
                self.w("**Обнаруженные проблемы:** не обнаружены.", "")
            overall = a.overall if a and a.audited else ""
            verdict = self._req_verdict(q.internal_id, fs, a)
            self.w(f"**Общая оценка:** {verdict}" + (f" {overall}" if overall else ""), "")
            for note in q.notes:
                self.w(f"_Примечание: {note}_", "")

    @staticmethod
    def _req_verdict(rid: str, fs: List[Finding], audit) -> str:
        conf = [f for f in fs if f.evidence_status == EvidenceStatus.CONFIRMED]
        if conf:
            worst = min(conf, key=lambda f: SEVERITY_ORDER[f.severity]).severity
            return f"требует доработки (худшее подтверждённое нарушение — {worst.value})."
        if fs:
            return "есть замечания, требующие ручной проверки."
        if audit is None or not audit.audited:
            return "подтверждённых проблем не найдено, LLM-аудит не выполнялся."
        if any(r.verdict == AssessmentVerdict.UNCERTAIN for r in audit.results):
            return "подтверждённых проблем нет, есть вопросы для уточнения."
        return "подтверждённых проблем не найдено."

    def finding_block(self, f: Finding) -> None:
        self.w(f"#### {f.finding_id} · [{f.severity.value}] {self.who(f)}", "")
        self.w(f"**Тип проблемы:** {f.problem_type}  ", f"**Критерий:** {CRITERION_RU[f.criterion]}  ",
               f"**Этап обнаружения:** {STAGE_RU[f.stage]}  ", "")
        for ev in f.evidence:
            loc = ev.locator.human() if ev.locator else "—"
            label = self.rid(ev.requirement_id) if ev.requirement_id else "фрагмент документа"
            self.w(f"**Расположение ({label}):** {loc}  ", "**Цитата из документа:**", "",
                   blockquote(f"«{ev.quote}»"), "")
        if f.context_analysis:
            self.w(f"**Анализ контекста:** {f.context_analysis}", "")
        self.w(f"**Что не так:** {f.explanation}", "", f"**Влияние:** {f.impact}", "",
               f"**Рекомендация:** {f.recommendation}", "",
               f"**Confidence:** {f.confidence.value}  ", f"**Evidence status:** {STATUS_RU[f.evidence_status]}  ", "")
        passed = sum(1 for c in f.checks if c.passed)
        if f.checks:
            self.w(f"<details><summary>Проверка доказательства: {passed}/{len(f.checks)} программных проверок пройдено"
                   "</summary>", "")
            for c in f.checks:
                self.w(f"- {'✅' if c.passed else '❌'} {c.name}" + (f" — {c.detail}" if c.detail else ""))
            for n in f.validation_notes:
                self.w(f"- 🔎 {n}")
            self.w("", "</details>", "")

    def confirmed(self) -> None:
        self.w("## 5. Подтверждённые нарушения", "")
        conf = [f for f in self.r.confirmed if f.cross_kind is None and f.stage != FindingStage.DOCUMENT]
        if not conf:
            self.w("Подтверждённых нарушений на уровне отдельных требований не обнаружено.", "")
        for f in conf:
            self.finding_block(f)

    def set_level(self) -> None:
        self.w("## 6. Проверка всего набора требований (ReqGraph)", "")
        g = self.r.graph
        self.w(f"Граф: узлов {g.nodes}, связей {g.edges}, компонент связности {g.components}. "
               f"Пар-кандидатов для сравнения: {len(g.candidate_pairs)}.", "")
        groups = [
            ("Противоречия", {CrossKind.CONTRADICTION, CrossKind.LOGIC_INCONSISTENCY}),
            ("Дубликаты", {CrossKind.DUPLICATE}),
            ("Конфликтующие значения и бизнес-правила", {CrossKind.NUMERIC_CONFLICT, CrossKind.BUSINESS_RULE_INCONSISTENCY}),
            ("Проблемы зависимостей и ссылок", {CrossKind.UNDEFINED_DEPENDENCY, CrossKind.BROKEN_REFERENCE}),
            ("Неописанные исходы в цепочках требований", {CrossKind.MISSING_FLOW}),
            ("Несогласованные термины", {CrossKind.TERM_INCONSISTENCY}),
        ]
        cross_conf = [f for f in self.r.confirmed if f.cross_kind is not None]
        for title, kinds in groups:
            items = [f for f in cross_conf if f.cross_kind in kinds]
            self.w(f"### {title}", "")
            if not items:
                self.w("Подтверждённых проблем не обнаружено.", "")
            for f in items:
                self.finding_block(f)
        docs = [f for f in self.r.confirmed if f.stage == FindingStage.DOCUMENT]
        self.w("### Полнота документа: незаполненные разделы и заглушки", "")
        if not docs:
            self.w("Подтверждённых проблем не обнаружено.", "")
        for f in docs:
            self.finding_block(f)
        other = [f for f in self.r.confirmed if f.cross_kind is None and len(f.requirement_ids) > 1
                 and f.stage != FindingStage.DOCUMENT]
        self.w("### Другие проблемы уровня документа", "")
        if other:
            for f in other:
                self.w(f"- {f.finding_id}: {f.problem_type} ({', '.join(self.rid(i) for i in f.requirement_ids)}) — см. раздел 5")
            self.w("")
        if self.r.id_issues:
            for i in self.r.id_issues:
                self.w(f"- {i}")
            self.w("")
        if not other and not self.r.id_issues:
            self.w("Не обнаружено.", "")
        if g.set_assessment:
            self.w("### Свойства спецификации в целом (ISO/IEC/IEEE 29148 п. 5.2.6, IEEE 830 п. 4.3)", "",
                   "| Характеристика | Оценка | Обоснование |", "|---|---|---|")
            mark = {"PASS": "✅", "ISSUE": "❌", "UNCERTAIN": "❓", "NOT_APPLICABLE": "➖"}
            for sa in g.set_assessment:
                refs = (" (" + ", ".join(self.rid(x) for x in sa.refs[:8]) + ")") if sa.refs else ""
                self.w(f"| {SET_CHARACTERISTIC_RU[sa.characteristic]} | {mark[sa.verdict.value]} {VERDICT_RU[sa.verdict]} | "
                       f"{cell(sa.comment, 400)}{cell(refs) if refs else ''} |")
            self.w("", "_Оценка характеристик набора — сводное суждение модели; дефектами считаются только "
                       "подтверждённые замечания выше._", "")
        self.traceability()
        if g.reviewed_non_conflicts:
            self.w("### Кажущиеся противоречия, снятые после проверки контекста", "",
                   "Эти пары похожи на конфликт, но относятся к разным условиям/ролям/операциям и **не** считаются дефектом.", "")
            for p in g.reviewed_non_conflicts:
                self.w(f"- {', '.join(self.rid(i) for i in p.requirement_ids)}: {p.reason}")
            self.w("")
        if g.isolated:
            self.w("### Потенциально изолированные требования", "",
                   "Для этих требований не найдено явных связей с другими (это не дефект, а повод проверить трассировку): "
                   + ", ".join(self.rid(i) for i in g.isolated), "")
        refs = [rel for rel in g.relations]
        if refs:
            self.w("<details><summary>Связи между требованиями</summary>", "",
                   "| Откуда | Куда | Тип | Основание | Источник |", "|---|---|---|---|---|")
            for rel in refs:
                self.w(f"| {self.rid(rel.source)} | {self.rid(rel.target)} | {rel.kind.value} | {cell(rel.evidence, 120)} | "
                       f"{'программно' if rel.origin == 'deterministic' else 'LLM'} |")
            self.w("", "</details>", "")

    def traceability(self) -> None:
        g, r = self.r.graph, self.r
        self.w("### Трассировка и покрытие (Traceability & Coverage)", "")
        traceable = sum(1 for f in r.findings if f.evidence and all(e.locator for e in f.evidence))
        self.w(f"- Замечаний с цитатой и расположением в документе: {traceable} из {len(r.findings)}.")
        linked = {x for rel in g.relations for x in (rel.source, rel.target)} | {s for ch in g.chains for s in ch.steps}
        self.w(f"- Требований, имеющих хотя бы одну связь или входящих в сценарий: {len(linked & set(self.req_index))} "
               f"из {len(r.requirements)}.")
        if g.coverage:
            covered = [c for c in g.coverage if c.verified_by]
            self.w(f"- Функциональных требований и бизнес-правил, покрытых критериями приёмки документа: "
                   f"{len(covered)} из {len(g.coverage)}.")
        self.w("")
        if g.chains:
            self.w("**Сценарии (цепочки требований):**", "")
            for ch in g.chains:
                self.w(f"- **{ch.name}:** " + " → ".join(self.rid(x) for x in ch.steps)
                       + (f" _(основа: {ch.basis})_" if ch.basis else ""))
            self.w("")
        gaps = [f for f in r.findings if f.cross_kind == CrossKind.MISSING_FLOW]
        gap_q = [h for h in r.hypotheses if h.scenario.startswith("Цепочка") and h.outcome == "QUESTION"]
        if gaps or gap_q:
            self.w("**Неописанные исходы шагов:** "
                   + ", ".join(f"{f.finding_id} ({f.evidence_status.value})" for f in gaps)
                   + (f"; вопросов для уточнения: {len(gap_q)} (раздел 8)" if gap_q else ""), "")
        implicit = [rel for rel in g.relations if not rel.explicit]
        if implicit:
            self.w("**Связи, которые следуют из смысла, но не описаны в документе явно** (не дефект, повод "
                   "для уточнения трассировки):", "")
            for rel in implicit[:30]:
                self.w(f"- {self.rid(rel.source)} → {self.rid(rel.target)} ({rel.kind.value}): {cell(rel.evidence, 160)}")
            self.w("")
        if g.coverage:
            uncovered = [c for c in g.coverage if not c.verified_by]
            if uncovered:
                self.w("**Требования без критериев приёмки в документе:** "
                       + ", ".join(self.label(c.requirement_id) for c in uncovered), "")
        # matrix
        fby: Dict[str, List[Finding]] = {}
        for f in r.findings:
            if f.evidence_status == EvidenceStatus.REJECTED:
                continue
            for i in f.requirement_ids:
                fby.setdefault(i, []).append(f)
        cov = {c.requirement_id: c.verified_by for c in g.coverage}
        self.w("<details><summary>Матрица трассировки</summary>", "",
               "| ID ReqMind AI | ID в документе | Тип | Связанные требования | Сценарии | Критерии приёмки | Замечания | Расположение |",
               "|---|---|---|---|---|---|---|---|")
        for q in r.requirements:
            rel = sorted({rl.target if rl.source == q.internal_id else rl.source for rl in g.relations
                          if q.internal_id in (rl.source, rl.target)} - {q.internal_id})
            chs = [ch.name for ch in g.chains if q.internal_id in ch.steps]
            ac = cov.get(q.internal_id)
            ac_txt = ("—" if ac is None else (", ".join(ac) if ac else "не покрыто"))
            fs = fby.get(q.internal_id, [])
            fs_txt = ", ".join(f"{f.finding_id}{'' if f.evidence_status == EvidenceStatus.CONFIRMED else '?'}" for f in fs) or "—"
            self.w(f"| {q.internal_id} | {cell(q.original_id or 'Отсутствует')} | {CATEGORY_RU[q.category]} | "
                   f"{cell(', '.join(rel))} | {cell('; '.join(chs), 120)} | {cell(ac_txt)} | {cell(fs_txt)} | "
                   f"{cell(q.locator.human(), 120)} |")
        self.w("", "_«F-xxx?» — замечание NEEDS_REVIEW; «—» в колонке критериев — тип требования не проверяется "
                   "критериями приёмки._", "", "</details>", "")

    def needs_review(self) -> None:
        items = self.r.by_status(EvidenceStatus.NEEDS_REVIEW)
        self.w("## 7. Возможные проблемы, требующие ручной проверки (NEEDS_REVIEW)", "",
               "Подозрение обосновано, но доказательство недостаточно. Не входят в число подтверждённых нарушений.", "")
        if not items:
            self.w("Нет.", "")
        for f in items:
            self.finding_block(f)

    def hypotheses(self) -> None:
        qs = [h for h in self.r.hypotheses if h.outcome == "QUESTION"]
        self.w("## 8. Гипотезы и вопросы для уточнения (Devil's Advocate)", "",
               "Гипотетический сценарий сам по себе не является дефектом. Ниже — вопросы, которые стоит обсудить "
               "с заказчиком.", "")
        if not qs:
            self.w("Нет." if not self.r.run.offline else "Этап не выполнялся (offline-режим).", "")
        for h in qs:
            self.w(f"- **{self.rid(h.requirement_id)}** — {h.scenario}. _Вопрос:_ {h.question}"
                   + (f" _(фрагмент: «{shorten(h.quote, 120)}»)_" if h.quote else ""))
        if qs:
            self.w("")
        promoted = [h for h in self.r.hypotheses if h.outcome == "PROMOTED"]
        if promoted:
            self.w("Сценарии, ставшие замечаниями после проверки: "
                   + ", ".join(f"{h.finding_ref} ({self.rid(h.requirement_id)})" for h in promoted), "")

    def priorities(self) -> None:
        self.w("## 9. Приоритеты исправления", "")
        for n, (title, items) in enumerate(fix_priorities(self.r), start=1):
            self.w(f"**{n}. {title}**", "")
            if not items:
                self.w("- нет", "")
                continue
            for f in sorted(items, key=lambda x: SEVERITY_ORDER[x.severity]):
                self.w(f"- {f.finding_id} [{f.severity.value}, {f.evidence_status.value}] {self.who(f)} — {f.problem_type}")
            self.w("")

    def conclusion(self) -> None:
        r = self.r
        self.w("## 10. Итоговое заключение", "")
        if r.readiness == ReadinessStatus.INCOMPLETE_ANALYSIS:
            self.w(f"⚠️ {r.readiness_reason} Итоговые выводы о готовности документа сделать нельзя; ниже — только то, "
                   "что подтверждено выполненными этапами.", "")
        prios = fix_priorities(r)
        before_dev, before_test = prios[0][1], prios[1][1]
        conf = r.confirmed
        if r.readiness == ReadinessStatus.NOT_READY:
            dev = "Нет. Сначала необходимо устранить блокирующие проблемы: " + ", ".join(f.finding_id for f in before_dev) + "."
        elif r.readiness == ReadinessStatus.INCOMPLETE_ANALYSIS:
            dev = "Вывод не делается — анализ неполный."
        elif before_dev:
            dev = ("Да, с ограничениями: до начала работ над затронутыми требованиями исправить "
                   + ", ".join(f.finding_id for f in before_dev) + ".")
        else:
            dev = "Да — подтверждённых блокирующих проблем не обнаружено."
        untestable = sorted({self.rid(i) for f in conf if f.criterion in TEST_BLOCKING for i in f.requirement_ids})
        if r.readiness == ReadinessStatus.INCOMPLETE_ANALYSIS:
            tests = "Вывод не делается — анализ неполный."
        elif untestable:
            tests = ("Да, кроме требований, для которых нет объективного критерия проверки: " + ", ".join(untestable)
                     + f" (замечания {', '.join(f.finding_id for f in before_test) or 'см. раздел 9'}).")
        else:
            tests = "Да — подтверждённых проблем проверяемости не обнаружено."
        blockers = [f for f in conf if f.severity in (Severity.CRITICAL, Severity.HIGH)]
        top = sorted(conf, key=lambda f: SEVERITY_ORDER[f.severity])[:5]
        questions = [h for h in r.hypotheses if h.outcome == "QUESTION"][:8]
        self.w(f"**Можно ли начинать разработку?** {dev}", "",
               f"**Можно ли составлять тест-кейсы?** {tests}", "",
               "**Какие проблемы блокируют работу?** "
               + ("; ".join(f"{f.finding_id} ({f.severity.value}) — {f.problem_type}" for f in blockers)
                  if blockers else "Подтверждённых CRITICAL/HIGH нет."), "",
               "**Наиболее важные исправления:** "
               + ("; ".join(f"{f.finding_id}: {f.recommendation.rstrip('.')}" for f in top) + "." if top
                  else "нет подтверждённых."), "")
        self.w("**Вопросы, требующие решения заказчика:**", "")
        nr = r.by_status(EvidenceStatus.NEEDS_REVIEW)[:8]
        if not questions and not nr:
            self.w("- нет", "")
        for h in questions:
            self.w(f"- {self.rid(h.requirement_id)}: {h.question}")
        for f in nr:
            self.w(f"- {f.finding_id} ({self.who(f)}): подтвердить или снять — {f.problem_type}")
        self.w("")

    def appendix(self) -> None:
        r = self.r
        self.w("## Приложение A. Безопасность: инструкции внутри документа", "")
        if r.security_notes:
            self.w("В тексте документа найдены фрагменты, похожие на инструкции для ИИ (prompt injection). "
                   "Они **не выполнялись** и рассматривались только как содержимое документа.", "")
            for n in r.security_notes:
                self.w(f"- {n.locator.human()}: «{shorten(n.text, 200)}» — {n.note}")
            self.w("")
        else:
            self.w("Не обнаружено.", "")
        rej = r.by_status(EvidenceStatus.REJECTED)
        self.w("## Приложение B. Отклонённые замечания (REJECTED)", "",
               "Замечания, которые не прошли проверку доказательств или оказались дубликатами. Приведены для прозрачности.", "")
        if not rej:
            self.w("Нет.", "")
        for f in rej:
            reason = f.validation_notes[-1] if f.validation_notes else "не подтверждено"
            failed = [c.name + (f" ({c.detail})" if c.detail else "") for c in f.checks if not c.passed]
            self.w(f"- {f.finding_id} {self.who(f)} — {f.problem_type}. "
                   f"Причина: {reason}" + (f" Не пройдено: {'; '.join(failed)}." if failed else ""))
        self.w("", "## Приложение C. Методика и ограничения", "", METHODOLOGY, "")

    def render(self) -> str:
        d = self.r.document
        self.w(f"# Отчёт ReqMind AI: проверка документа «{d.name}»", "",
               "_Evidence-based Requirements Analysis. Отчёт сформирован автоматически; исходный документ не изменялся._", "")
        self.passport()
        self.overview()
        self.id_table()
        self.individual()
        self.confirmed()
        self.set_level()
        self.needs_review()
        self.hypotheses()
        self.priorities()
        self.conclusion()
        self.appendix()
        return redact("\n".join(self.lines).rstrip() + "\n")



class ShortReport(MarkdownReport):
    """Compact report for the jury: every mandatory part of the task, one line per item."""

    def render(self) -> str:  # type: ignore[override]
        r, d, run = self.r, self.r.document, self.r.run
        s = summary(r)
        conf = sorted(r.confirmed, key=lambda f: (SEVERITY_ORDER[f.severity], f.finding_id))
        self.w(f"# ReqMind AI — краткий отчёт: «{d.name}»", "",
               "_Сокращённая версия для быстрого просмотра. Полный отчёт с цитатами, журналом проверок и матрицей "
               "трассировки — в одноимённом файле без суффикса `_short`._", "")
        # 1. passport
        self.w("## 1. Паспорт прогона", "",
               f"**Документ:** {d.name} · **SHA-256:** `{d.sha256[:16]}…` · "
               f"**Дата:** {run.started_at.strftime('%Y-%m-%d %H:%M')}  ",
               f"**Агент:** ReqMind AI, тег v{run.version}" + (f", коммит {run.git_commit}" if run.git_commit else "")
               + f" · **Модель:** {run.model}  ",
               f"**Токены:** {self._tokens()} · **Стоимость:** {self._cost()}", "")
        for wmsg in d.warnings:
            if wmsg.startswith("КАЧЕСТВО"):
                self.w(f"> ⚠️ {wmsg}", "")
        # 2. summary
        self.w("## 2. Сводка", "",
               f"**Требований:** {s['requirements_total']} · **Подтверждённых нарушений:** {s['confirmed_findings']} "
               f"(CRITICAL {s['critical']}, HIGH {s['high']}, MEDIUM {s['medium']}, LOW {s['low']}) · "
               f"на ручную проверку: {s['needs_review']} · отклонено валидатором: {s['rejected']}", "",
               f"**Статус готовности: {r.readiness.value}** — {r.readiness_reason}", "")
        self.critical_list()
        # 3. slicing
        self.w("## 3. Как агент нарезал требования", "",
               "| ID в отчёте | ID в документе | Тип | Формулировка (кратко) | Где |", "|---|---|---|---|---|")
        for q in r.requirements:
            loc = q.locator.human().split(", раздел")[0]
            self.w(f"| {q.internal_id} | {cell(q.original_id or '—')} | {CATEGORY_RU[q.category]} | "
                   f"{cell(shorten(q.text, 70))} | {cell(loc)} |")
        self.w("")
        # 4. per requirement
        by_req: Dict[str, List[Finding]] = {}
        for f in r.findings:
            if f.evidence_status != EvidenceStatus.REJECTED:
                for i in f.requirement_ids:
                    by_req.setdefault(i, []).append(f)
        audits = {a.requirement_id: a for a in r.audits}
        self.w("## 4. Проверка каждого требования", "",
               "✅ — нарушений нет · ⚠️ — есть замечания на ручную проверку · ❌ — подтверждённое нарушение", "",
               "| ID | Итог | Критерии с проблемами | Замечания |", "|---|---|---|---|")
        for q in r.requirements:
            fs = by_req.get(q.internal_id, [])
            confirmed_here = [f for f in fs if f.evidence_status == EvidenceStatus.CONFIRMED]
            mark = "❌" if confirmed_here else ("⚠️" if fs else "✅")
            a = audits.get(q.internal_id)
            bad = sorted({CRITERION_RU[x.criterion] for x in (a.results if a and a.audited else [])
                          if x.verdict == AssessmentVerdict.ISSUE} | {CRITERION_RU[f.criterion] for f in confirmed_here})
            self.w(f"| {q.display_id} | {mark} | {cell(', '.join(bad))} | "
                   f"{cell(', '.join(f.finding_id for f in fs))} |")
        self.w("")
        # 5. findings one-liners
        self.w("## 5. Подтверждённые нарушения", "")
        if not conf:
            self.w("Не обнаружено.", "")
        for f in conf:
            ev = f.evidence[0] if f.evidence else None
            where = ev.locator.human().split(", раздел")[0] if ev and ev.locator else "—"
            quote = f" «{shorten(ev.quote, 110)}» ({where})." if ev else ""
            self.w(f"- **{f.finding_id} [{f.severity.value}] {self.who(f)} — {f.problem_type.rstrip('.')}.**{quote} "
                   f"{shorten(f.explanation, 220)} _Исправить:_ {shorten(f.recommendation, 160)}")
        self.w("")
        # 6. set level
        g = r.graph
        self.w("## 6. Проверка всего набора требований", "")
        if g.set_assessment:
            mark = {"PASS": "✅", "ISSUE": "❌", "UNCERTAIN": "❓", "NOT_APPLICABLE": "➖"}
            self.w("| Свойство набора (ISO 29148 5.2.6 / IEEE 830 4.3) | Оценка | Кратко |", "|---|---|---|")
            for a in g.set_assessment:
                self.w(f"| {SET_CHARACTERISTIC_RU[a.characteristic]} | {mark[a.verdict.value]} | {cell(shorten(a.comment, 150))} |")
            self.w("")
        cross = [f for f in conf if f.cross_kind is not None]
        self.w(f"- Противоречия, дубликаты, ссылки, пробелы сценариев: "
               + (", ".join(f"{f.finding_id} ({CROSS_KIND_RU_SHORT.get(f.cross_kind.value, f.cross_kind.value)})"
                            for f in cross) if cross else "подтверждённых нет") + ".")
        if g.reviewed_non_conflicts:
            self.w(f"- Кажущихся противоречий снято после проверки контекста: {len(g.reviewed_non_conflicts)}.")
        linked = {x for rel in g.relations for x in (rel.source, rel.target)} | {x for ch in g.chains for x in ch.steps}
        self.w(f"- Трассировка: связаны {len(linked & set(self.req_index))} из {len(r.requirements)} требований, "
               f"сценариев восстановлено: {len(g.chains)}"
               + (f", покрыто критериями приёмки: {s['coverage_verified']} из {s['coverage_targets']}" if g.coverage else "")
               + ".")
        self.w("")
        # 7. conclusion (same logic as the full report, renumbered)
        before = len(self.lines)
        self.conclusion()
        self.lines[before] = "## 7. Итог"
        self.w("_Методика: адаптированные критерии ISO/IEC/IEEE 29148:2018 (5.2.5, 5.2.6) и IEEE 830-1998 (4.3); "
               "не сертификационная проверка. Каждое подтверждённое нарушение имеет цитату, найденную программно в "
               "тексте документа, и прошло независимую проверку._")
        return redact("\n".join(self.lines).rstrip() + "\n")


CROSS_KIND_RU_SHORT = {
    "CONTRADICTION": "противоречие", "DUPLICATE": "дубликат", "NUMERIC_CONFLICT": "конфликт значений",
    "BUSINESS_RULE_INCONSISTENCY": "несогласованные правила", "UNDEFINED_DEPENDENCY": "неопределённая зависимость",
    "LOGIC_INCONSISTENCY": "логическая несогласованность", "TERM_INCONSISTENCY": "термины",
    "BROKEN_REFERENCE": "битая ссылка", "MISSING_FLOW": "пробел в сценарии",
}

def build_json(result: AuditResult) -> str:
    data = result.model_dump(mode="json")
    data["summary"] = summary(result)
    data["document"].pop("blocks", None)  # full text is not duplicated into the JSON
    data["document"]["blocks_count"] = len(result.document.blocks)
    return redact(json.dumps(data, ensure_ascii=False, indent=2))


def write_reports(result: AuditResult, output_md: Path) -> Tuple[Path, Path]:
    output_md = output_md if output_md.suffix.lower() == ".md" else output_md.with_suffix(".md")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    src = Path(result.document.path).resolve()
    if output_md.resolve() == src or output_md.with_suffix(".json").resolve() == src:
        raise ValueError("Путь отчёта совпадает с исходным документом — исходный файл нельзя перезаписывать.")
    output_json = output_md.with_suffix(".json")
    archive_previous(output_md)
    output_md.write_text(MarkdownReport(result).render(), encoding="utf-8")
    short_path(output_md).write_text(ShortReport(result).render(), encoding="utf-8")
    output_json.write_text(build_json(result), encoding="utf-8")
    return output_md, output_json


def archive_previous(output_md: Path) -> Optional[Path]:
    """Move an existing report set to <dir>/history/<stem>_<timestamp>* so a rerun never destroys it."""
    import shutil
    from datetime import datetime as _dt

    existing = [p for p in (output_md, short_path(output_md), output_md.with_suffix(".json")) if p.exists()]
    if not existing:
        return None
    stamp = _dt.fromtimestamp(output_md.with_suffix(".json").stat().st_mtime if output_md.with_suffix(".json").exists()
                              else existing[0].stat().st_mtime).strftime("%Y%m%d_%H%M%S")
    hist = output_md.parent / "history"
    hist.mkdir(parents=True, exist_ok=True)
    for p in existing:
        shutil.move(str(p), str(hist / f"{p.stem}_{stamp}{p.suffix}"))
    return hist


def short_path(output_md: Path) -> Path:
    return output_md.with_name(output_md.stem + "_short.md")

