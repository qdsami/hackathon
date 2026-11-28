"""ReqMind AI — web interface (Streamlit).

Run:  python -m reqmind ui      (or: streamlit run src/reqmind/ui/app.py)

The interface is a showcase on top of the same pipeline the CLI uses; the CLI stays the
official way to run the check. Opening an existing audit_report.json costs no tokens.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:  # allow `streamlit run src/reqmind/ui/app.py` without install
    sys.path.insert(0, str(ROOT / "src"))

from reqmind import __version__  # noqa: E402
from reqmind.config import estimate_cost, load_settings  # noqa: E402
from reqmind.core.exceptions import DocumentError, LLMError  # noqa: E402
from reqmind.core.models import (  # noqa: E402
    CATEGORY_RU,
    CRITERION_RU,
    SET_CHARACTERISTIC_RU,
    STAGE_RU,
    VERDICT_RU,
    AuditResult,
    Criterion,
    EvidenceStatus,
    Finding,
    ReadinessStatus,
    Severity,
)
from reqmind.reporting.report_builder import MarkdownReport, ShortReport, build_json, summary  # noqa: E402
from reqmind.reporting.templates import READINESS_RU  # noqa: E402
from reqmind.utils.text_utils import shorten  # noqa: E402

SEV_ICON = {Severity.CRITICAL: "🟥", Severity.HIGH: "🟧", Severity.MEDIUM: "🟨", Severity.LOW: "🟦"}
STATUS_ICON = {EvidenceStatus.CONFIRMED: "✅", EvidenceStatus.NEEDS_REVIEW: "❓", EvidenceStatus.REJECTED: "🚫"}
READY_COLOR = {
    ReadinessStatus.READY: "green",
    ReadinessStatus.READY_WITH_RESERVATIONS: "orange",
    ReadinessStatus.NOT_READY: "red",
    ReadinessStatus.INCOMPLETE_ANALYSIS: "violet",
}
EXAMPLES = {
    "Документ хакатона (docs/requirements.md)": ROOT / "docs" / "requirements.md",
    "Синтетический демо-документ (examples/demo_requirements.md)": ROOT / "examples" / "demo_requirements.md",
}
STEP_RU = ["Загрузка документа", "Извлечение текста", "Выделение требований", "Индивидуальный аудит",
           "ReqGraph: связи и трассировка", "Devil's Advocate", "Проверка доказательств", "Формирование отчёта"]


# ----------------------------------------------------------------------------
def settings_():
    # REQMIND_ENV_FILE lets tests point the UI at a different (or missing) .env
    env = Path(os.getenv("REQMIND_ENV_FILE") or (ROOT / ".env"))
    return load_settings(env if env.exists() else None)


def run_analysis(path: Path, offline: bool, use_cache: bool) -> AuditResult:
    from reqmind.analysis.pipeline import run_pipeline

    settings = settings_()
    provider = None
    provider_label, model_label = "нет (offline)", "—"
    if not offline:
        from reqmind.llm.client import GeminiProvider

        provider = GeminiProvider(settings)
        provider_label, model_label = GeminiProvider.name, provider.model
        if use_cache:
            cache_dir = Path(settings.cache_dir)
            provider.enable_cache(cache_dir if cache_dir.is_absolute() else ROOT / cache_dir)
    bar = st.progress(0.0, text="Подготовка…")

    def progress(i: int, total: int, label: str) -> None:
        bar.progress((i - 1) / total, text=f"[{i}/{total}] {STEP_RU[i - 1]}…")

    result = run_pipeline(str(path), provider, model_label=model_label, provider_label=provider_label,
                          progress=progress, temperature=settings.temperature)
    if provider is not None:
        result.run.cache_hits = provider.cache_hits
        result.run.usage = provider.usage
        result.run.cost_estimate_usd, result.run.cost_note = estimate_cost(provider.usage)
        result.run.model = provider.describe_model()
        if provider.weak_decisive_stages():
            result.document.warnings.insert(0, "КАЧЕСТВО: решающие этапы выполнены лёгкой резервной моделью, потому "
                                               "что сильные модели недоступны. Отчёт может пропускать противоречия — "
                                               "повторите проверку позже (кэш сэкономит остальные этапы).")
        if provider.switch_note:
            result.document.warnings.append("Смена модели во время анализа: " + provider.switch_note)
    bar.progress(1.0, text="Готово")
    return result


def save_reports(result: AuditResult) -> Path:
    from reqmind.reporting.report_builder import write_reports

    out_dir = Path(os.getenv("REQMIND_UI_REPORTS_DIR") or (ROOT / "reports" / "ui"))
    stem = Path(result.document.name).stem + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    md, _ = write_reports(result, out_dir / f"{stem}.md")
    return md


def label(result: AuditResult, rid: str) -> str:
    r = result.requirement(rid)
    if r is None:
        return rid
    return r.display_id if r.original_id else f"{rid} «{shorten(r.text.lstrip('*-|0123456789. '), 40)}»"


def who(result: AuditResult, f: Finding) -> str:
    if f.requirement_ids:
        return ", ".join(label(result, i) for i in f.requirement_ids)
    loc = next((e.locator.human() for e in f.evidence if e.locator), "")
    return "фрагмент документа" + (f" ({loc})" if loc else "")


# ----------------------------------------------------------------------------
def show_finding(result: AuditResult, f: Finding, expanded: bool = False) -> None:
    title = (f"{SEV_ICON[f.severity]} {f.finding_id} · {f.severity.value} · {who(result, f)} — "
             f"{f.problem_type}  {STATUS_ICON[f.evidence_status]}")
    with st.expander(title, expanded=expanded):
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Критерий:** {CRITERION_RU[f.criterion]}")
        c2.markdown(f"**Этап:** {STAGE_RU[f.stage]}")
        c3.markdown(f"**Статус:** {f.evidence_status.value} · уверенность {f.confidence.value}")
        for ev in f.evidence:
            loc = ev.locator.human() if ev.locator else "—"
            st.markdown(f"**Цитата** ({label(result, ev.requirement_id) if ev.requirement_id else 'фрагмент'}, {loc}):")
            st.info(f"«{ev.quote}»")
        if f.context_analysis:
            st.markdown(f"**Анализ контекста:** {f.context_analysis}")
        st.markdown(f"**Что не так:** {f.explanation}")
        st.markdown(f"**Влияние:** {f.impact}")
        st.markdown(f"**Рекомендация:** {f.recommendation}")
        if f.checks:
            passed = sum(1 for c in f.checks if c.passed)
            st.caption(f"Проверка доказательства: {passed}/{len(f.checks)} программных проверок пройдено")
            for c in f.checks:
                st.caption(("✅ " if c.passed else "❌ ") + c.name + (f" — {c.detail}" if c.detail else ""))
            for n in f.validation_notes:
                st.caption("🔎 " + n)


def tab_overview(result: AuditResult) -> None:
    s = summary(result)
    color = READY_COLOR[result.readiness]
    st.markdown(f"### Статус готовности: :{color}[**{result.readiness.value}**]")
    st.caption(f"{READINESS_RU[result.readiness]}. {result.readiness_reason}")
    m = st.columns(6)
    m[0].metric("Требований", s["requirements_total"])
    m[1].metric("Нарушений", s["confirmed_findings"], help="Подтверждённые (CONFIRMED)")
    m[2].metric("Крит/High", f"{s['critical']}/{s['high']}", help="CRITICAL / HIGH")
    m[3].metric("Med/Low", f"{s['medium']}/{s['low']}", help="MEDIUM / LOW")
    m[4].metric("Проверить", s["needs_review"], help="NEEDS_REVIEW — требуют ручной проверки")
    m[5].metric("Отклонено", s["rejected"], help="REJECTED — не подтвердились при проверке доказательств")

    st.markdown("#### Список критичных дефектов")
    groups = [
        ("Непроверяемые формулировки", lambda f: f.criterion in (Criterion.VERIFIABLE, Criterion.SPECIFIC)),
        ("Противоречивые требования", lambda f: f.criterion == Criterion.CONSISTENT),
        ("Неполные формулировки и пропуски", lambda f: f.criterion == Criterion.COMPLETE),
    ]
    cols = st.columns(3)
    for col, (title, pred) in zip(cols, groups):
        items = [f for f in result.confirmed if pred(f)]
        col.markdown(f"**{title}** ({len(items)})")
        if not items:
            col.caption("нет")
        for f in sorted(items, key=lambda x: list(Severity).index(x.severity))[:12]:
            col.markdown(f"{SEV_ICON[f.severity]} `{f.finding_id}` {shorten(who(result, f), 40)} — {f.problem_type}")

    st.markdown("#### Ход анализа")
    st.dataframe([{"Этап": x.name, "Состояние": x.state.value, "LLM-запросов": x.llm_calls,
                   "Детали": shorten(x.detail, 160)} for x in result.stages],
                 hide_index=True, use_container_width=True)
    for w in result.document.warnings[:6]:
        st.warning(w)


def tab_findings(result: AuditResult) -> None:
    c1, c2, c3 = st.columns(3)
    statuses = c1.multiselect("Статус", [s.value for s in EvidenceStatus],
                              default=[EvidenceStatus.CONFIRMED.value, EvidenceStatus.NEEDS_REVIEW.value])
    severities = c2.multiselect("Серьёзность", [s.value for s in Severity], default=[s.value for s in Severity])
    stages = c3.multiselect("Этап", sorted({STAGE_RU[f.stage] for f in result.findings}))
    items = [f for f in result.findings if f.evidence_status.value in statuses and f.severity.value in severities
             and (not stages or STAGE_RU[f.stage] in stages)]
    st.caption(f"Показано замечаний: {len(items)} из {len(result.findings)}")
    for f in items:
        show_finding(result, f)


def tab_requirements(result: AuditResult) -> None:
    st.markdown("#### Как агент нарезал требования")
    st.dataframe([{"ID ReqMind AI": r.internal_id, "ID в документе": r.original_id or "Отсутствует",
                   "Тип": CATEGORY_RU[r.category], "Формулировка": shorten(r.text, 120),
                   "Расположение": r.locator.human()} for r in result.requirements],
                 hide_index=True, use_container_width=True)
    st.markdown("#### Проверка требования по критериям")
    options = {label(result, r.internal_id): r for r in result.requirements}
    if not options:
        return
    chosen = options[st.selectbox("Требование", list(options))]
    st.info(chosen.text)
    audit = next((a for a in result.audits if a.requirement_id == chosen.internal_id), None)
    if audit and audit.audited:
        mark = {"PASS": "✅", "ISSUE": "❌", "UNCERTAIN": "❓", "NOT_APPLICABLE": "➖"}
        st.dataframe([{"Критерий": CRITERION_RU[c.criterion], "Результат": f"{mark[c.verdict.value]} {VERDICT_RU[c.verdict]}",
                       "Комментарий": c.comment} for c in audit.results], hide_index=True, use_container_width=True)
        if audit.overall:
            st.caption(audit.overall)
    else:
        st.caption(audit.overall if audit else "Оценка не выполнялась.")
    related = [f for f in result.findings if chosen.internal_id in f.requirement_ids
               and f.evidence_status != EvidenceStatus.REJECTED]
    for f in related:
        show_finding(result, f)


def tab_set(result: AuditResult) -> None:
    g = result.graph
    if g.set_assessment:
        st.markdown("#### Свойства спецификации в целом (ISO/IEC/IEEE 29148 п. 5.2.6, IEEE 830 п. 4.3)")
        mark = {"PASS": "✅", "ISSUE": "❌", "UNCERTAIN": "❓", "NOT_APPLICABLE": "➖"}
        st.dataframe([{"Характеристика": SET_CHARACTERISTIC_RU[a.characteristic],
                       "Оценка": f"{mark[a.verdict.value]} {VERDICT_RU[a.verdict]}", "Обоснование": a.comment}
                      for a in g.set_assessment], hide_index=True, use_container_width=True)
    st.markdown("#### Трассировка и покрытие")
    c1, c2, c3 = st.columns(3)
    linked = {x for rel in g.relations for x in (rel.source, rel.target)} | {s for ch in g.chains for s in ch.steps}
    c1.metric("Требований со связями", f"{len(linked & {r.internal_id for r in result.requirements})} / {len(result.requirements)}")
    if g.coverage:
        c2.metric("Покрыто критериями приёмки", f"{sum(1 for c in g.coverage if c.verified_by)} / {len(g.coverage)}")
    c3.metric("Сценариев (цепочек)", len(g.chains))
    for ch in g.chains:
        st.markdown(f"**{ch.name}:** " + " → ".join(label(result, x) for x in ch.steps))
    implicit = [r for r in g.relations if not r.explicit]
    if implicit:
        with st.expander(f"Неявные связи ({len(implicit)}) — следуют из смысла, но не записаны в документе"):
            for rel in implicit:
                st.markdown(f"- {label(result, rel.source)} → {label(result, rel.target)} ({rel.kind.value}): {rel.evidence}")
    if g.reviewed_non_conflicts:
        with st.expander("Кажущиеся противоречия, снятые после проверки контекста"):
            for p in g.reviewed_non_conflicts:
                st.markdown(f"- {', '.join(label(result, i) for i in p.requirement_ids)}: {p.reason}")
    uncovered = [c for c in g.coverage if not c.verified_by]
    if uncovered:
        st.caption("Без критериев приёмки: " + ", ".join(label(result, c.requirement_id) for c in uncovered))


def tab_questions(result: AuditResult) -> None:
    qs = [h for h in result.hypotheses if h.outcome == "QUESTION"]
    st.caption("Гипотезы Devil's Advocate и пробелы в сценариях — вопросы к заказчику, не дефекты.")
    if not qs:
        st.write("Нет вопросов.")
    for h in qs:
        st.markdown(f"- **{label(result, h.requirement_id)}** — {h.scenario}. *Вопрос:* {h.question}")
    if result.security_notes:
        st.markdown("#### Безопасность")
        for n in result.security_notes:
            st.warning(f"{n.locator.human()}: «{shorten(n.text, 160)}» — {n.note}")


def tab_passport(result: AuditResult) -> None:
    run, d = result.run, result.document
    rows = [
        ("Документ", d.name), ("SHA-256", d.sha256), ("Дата проверки", run.started_at.strftime("%Y-%m-%d %H:%M:%S")),
        ("Версия агента", f"v{run.version}" + (f", коммит {run.git_commit}" if run.git_commit else "")),
        ("Провайдер", run.provider), ("Модель", run.model),
        ("Токены", ", ".join(f"{m}: {u['input']:,} / {u['output'] + u['thinking']:,}" for m, u in run.usage.items())
         or "—"),
        ("Ответов из кэша", str(run.cache_hits)),
        ("Оценка стоимости", f"≈ ${run.cost_estimate_usd:.3f}" if run.cost_estimate_usd is not None else "—"),
        ("Исходный файл не изменён", "да" if result.source_unchanged else "не подтверждено"),
        ("Основа критериев", run.criteria_basis),
    ]
    st.dataframe([{"Параметр": a, "Значение": b} for a, b in rows], hide_index=True, use_container_width=True)


def show_result(result: AuditResult, md_path: Optional[Path] = None) -> None:
    st.subheader(f"Отчёт: {result.document.name}")
    md_text = MarkdownReport(result).render()
    c0, c1, c2, c3 = st.columns([1, 1, 1, 2])
    c0.download_button("⬇ Краткий .md", ShortReport(result).render().encode("utf-8"),
                       file_name=Path(result.document.name).stem + "_audit_short.md", mime="text/markdown")
    c1.download_button("⬇ Отчёт .md", md_text.encode("utf-8"), file_name=Path(result.document.name).stem + "_audit.md",
                       mime="text/markdown")
    c2.download_button("⬇ Данные .json", build_json(result).encode("utf-8"),
                       file_name=Path(result.document.name).stem + "_audit.json", mime="application/json")
    if md_path:
        c3.caption(f"Сохранено: {md_path}")
    tabs = st.tabs(["Сводка", "Нарушения", "Требования", "Набор и трассировка", "Вопросы заказчику", "Паспорт"])
    with tabs[0]:
        tab_overview(result)
    with tabs[1]:
        tab_findings(result)
    with tabs[2]:
        tab_requirements(result)
    with tabs[3]:
        tab_set(result)
    with tabs[4]:
        tab_questions(result)
    with tabs[5]:
        tab_passport(result)


# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="ReqMind AI", page_icon="🧠", layout="wide")
    st.title("🧠 ReqMind AI")
    st.caption("Evidence-based анализ качества документов требований · каждое нарушение подтверждено цитатой")
    settings = settings_()

    with st.sidebar:
        st.markdown(f"**Версия** v{__version__}")
        if settings.has_api_key:
            st.success("Ключ Gemini задан (значение скрыто)")
        else:
            st.error("Ключ Gemini не задан — доступен только offline-режим. См. README: файл .env")
        st.markdown(f"**Основная модель:** `{settings.model}`")
        if settings.light_model:
            st.markdown(f"**Массовые этапы:** `{settings.light_model}`")
        if settings.fallback_models:
            st.markdown("**Резерв:** " + ", ".join(f"`{m}`" for m in settings.fallback_models))
        offline = st.toggle("Offline (без LLM, бесплатно)", value=not settings.has_api_key,
                            disabled=not settings.has_api_key)
        use_cache = st.toggle("Кэш ответов модели", value=True,
                              help="Повторный прогон того же документа не тратит токены")

    mode = st.radio("Что сделать", ["Проверить документ", "Открыть готовый отчёт (JSON)"], horizontal=True)
    if mode == "Проверить документ":
        source = st.radio("Документ", ["Загрузить файл"] + list(EXAMPLES), horizontal=False)
        uploaded = st.file_uploader("PDF, DOCX, TXT или MD", type=["pdf", "docx", "txt", "md"]) \
            if source == "Загрузить файл" else None
        if st.button("▶ Запустить проверку", type="primary"):
            if source == "Загрузить файл":
                if uploaded is None:
                    st.warning("Сначала выберите файл.")
                    return
                tmp = Path(tempfile.mkdtemp(prefix="reqmind_")) / uploaded.name
                tmp.write_bytes(uploaded.getvalue())  # the original file stays untouched
                path = tmp
            else:
                path = EXAMPLES[source]
            try:
                result = run_analysis(path, offline, use_cache)
                md_path = save_reports(result)
                st.session_state["result_json"] = result.model_dump_json()
                st.session_state["md_path"] = str(md_path)
            except DocumentError as exc:
                st.error(f"Ошибка документа: {exc}")
            except LLMError as exc:
                st.error(f"Ошибка Gemini API: {exc}")
    else:
        default = ROOT / "reports" / "audit_report.json"
        up = st.file_uploader("audit_report.json", type=["json"])
        if up is not None:
            st.session_state["result_json"] = json.dumps(json.loads(up.getvalue().decode("utf-8")))
            st.session_state["md_path"] = ""
        elif default.exists() and st.button(f"Открыть {default.relative_to(ROOT)}"):
            st.session_state["result_json"] = default.read_text(encoding="utf-8")
            st.session_state["md_path"] = ""

    if st.session_state.get("result_json"):
        result = AuditResult.model_validate_json(st.session_state["result_json"])
        st.divider()
        show_result(result, Path(st.session_state["md_path"]) if st.session_state.get("md_path") else None)


def list_examples() -> List[str]:
    return [str(p) for p in EXAMPLES.values()]


main()
