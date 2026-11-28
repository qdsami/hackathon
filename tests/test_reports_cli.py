"""Tests 14–17 (+20 for CLI): reports, missing key, API errors, retries, CLI commands."""

from __future__ import annotations

import json
import shutil

import pytest
from typer.testing import CliRunner

from reqmind.analysis.pipeline import run_pipeline
from reqmind.cli import app
from reqmind.config import load_settings
from reqmind.core.exceptions import (
    LLMAuthError,
    LLMInvalidResponseError,
    LLMQuotaError,
    LLMTransientError,
    MissingAPIKeyError,
)
from reqmind.core.schemas import ExtractionResponse
from reqmind.ingestion.loader import sha256_of
from reqmind.llm.client import call_with_retries, classify_api_error
from reqmind.llm.fake import FakeProvider
from reqmind.reporting.report_builder import write_reports

runner = CliRunner()
FAKE_KEY = "AIzaSyTEST-not-a-real-key-1234567890abcd"


# 14–15. Markdown + JSON
def test_markdown_and_json_reports(demo_path, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    src = tmp_path / "demo.md"
    shutil.copy(demo_path, src)
    before = sha256_of(src)
    res = run_pipeline(str(src), FakeProvider(), "fake-model", "fake")
    md, js = write_reports(res, tmp_path / "out" / "audit_report.md")
    text = md.read_text(encoding="utf-8")
    for section in ("Паспорт проверки", "Общая сводка", "Как агент нарезал требования",
                    "Индивидуальная проверка", "Подтверждённые нарушения", "Проверка всего набора",
                    "Приоритеты исправления", "Итоговое заключение", "Статус готовности документа"):
        assert section in text
    assert "| REQ-AI-001 | Отсутствует |" in text or "Отсутствует" in text
    assert "Evidence status:** CONFIRMED" in text
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["summary"]["requirements_total"] == len(res.requirements)
    assert data["summary"]["confirmed_findings"] == len(res.confirmed)
    assert all(f["evidence_status"] in ("CONFIRMED", "NEEDS_REVIEW", "REJECTED") for f in data["findings"])
    # secrets never leak; the source is untouched
    assert FAKE_KEY not in text and FAKE_KEY not in js.read_text(encoding="utf-8")
    assert sha256_of(src) == before and res.source_unchanged is True


def test_report_cannot_overwrite_source(demo_path, tmp_path):
    src = tmp_path / "demo.md"
    shutil.copy(demo_path, src)
    res = run_pipeline(str(src), FakeProvider(), "m", "p")
    with pytest.raises(ValueError):
        write_reports(res, src)


# 16. missing API key
def test_missing_api_key_message():
    s = load_settings()
    assert not s.has_api_key
    with pytest.raises(MissingAPIKeyError) as e:
        s.require_api_key()
    assert "Gemini API key not found." in str(e.value) and "Copy .env.example to .env" in str(e.value)


def test_cli_analyze_without_key_exits_cleanly(demo_path):
    r = runner.invoke(app, ["analyze", str(demo_path)])
    assert r.exit_code == 2
    assert "Gemini API key not found." in r.output


def test_placeholder_key_is_not_a_key(monkeypatch):
    for placeholder in ("PASTE_YOUR_API_KEY_HERE", "your_gemini_api_key_here"):
        monkeypatch.setenv("GEMINI_API_KEY", placeholder)
        assert not load_settings().has_api_key


# 17. API errors
def _client_error(code, status, message):
    from google.genai import errors

    return errors.ClientError(code, {"error": {"code": code, "status": status, "message": message}})


def test_api_error_mapping():
    from google.genai import errors

    assert isinstance(classify_api_error(_client_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key.")), LLMAuthError)
    assert isinstance(classify_api_error(_client_error(403, "PERMISSION_DENIED", "denied")), LLMAuthError)
    quota = classify_api_error(_client_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded. Please retry in 7s."))
    assert isinstance(quota, LLMQuotaError) and quota.retry_after == 7.0
    srv = errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})
    assert isinstance(classify_api_error(srv), LLMTransientError)
    assert isinstance(classify_api_error(TimeoutError("read timeout")), LLMTransientError)
    assert isinstance(classify_api_error(ConnectionError("no route")), LLMTransientError)
    msg = str(classify_api_error(_client_error(400, "INVALID_ARGUMENT", f"API key not valid {FAKE_KEY}")))
    assert FAKE_KEY not in msg


def test_retries_are_bounded_with_backoff():
    sleeps, calls = [], []

    def always_busy():
        calls.append(1)
        raise _client_error(429, "RESOURCE_EXHAUSTED", "rate limit")

    with pytest.raises(LLMQuotaError):
        call_with_retries(always_busy, max_retries=3, sleep=sleeps.append)
    assert len(calls) == 4 and len(sleeps) == 3
    assert sleeps[0] < sleeps[1] < sleeps[2]  # exponential back-off

    calls.clear()

    def bad_key():
        calls.append(1)
        raise _client_error(401, "UNAUTHENTICATED", "bad key")

    with pytest.raises(LLMAuthError):
        call_with_retries(bad_key, max_retries=3, sleep=sleeps.append)
    assert len(calls) == 1  # auth errors are not retried

    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise TimeoutError("timeout")
        return "ok"

    assert call_with_retries(flaky, max_retries=3, sleep=lambda s: None) == "ok"


def test_invalid_model_output_repaired_or_reported():
    answers = iter(["это не JSON", '```json\n{"items": []}\n```'])
    prov = FakeProvider({"extraction": lambda d: next(answers)})
    assert prov.generate("extraction", "s", "<document_data>[]</document_data>", ExtractionResponse).items == []
    assert prov.calls == 2

    prov = FakeProvider({"extraction": lambda d: '{"items": [{"segment_id": 1}]}'})
    with pytest.raises(LLMInvalidResponseError):
        prov.generate("extraction", "s", "<document_data>[]</document_data>", ExtractionResponse)
    assert prov.calls == 3  # bounded


def test_stage_failure_marks_incomplete(demo_path):
    def boom(data):
        raise LLMTransientError("сеть недоступна")

    res = run_pipeline(str(demo_path), FakeProvider({"audit": boom}), "fake", "fake")
    assert res.readiness.value == "INCOMPLETE ANALYSIS"
    stage = next(s for s in res.stages if s.name == "Индивидуальный аудит")
    assert stage.state.value == "FAILED"


def test_auth_error_aborts_pipeline(demo_path):
    def denied(data):
        raise LLMAuthError("ключ отклонён")

    with pytest.raises(LLMAuthError):
        run_pipeline(str(demo_path), FakeProvider({"extraction": denied}), "fake", "fake")


# CLI
def test_cli_offline_with_cyrillic_path(demo_path, tmp_path):
    folder = tmp_path / "Мои отчёты" / "итог 1"
    src_dir = tmp_path / "Входные данные"
    src_dir.mkdir()
    src = src_dir / "ТЗ банка.md"
    shutil.copy(demo_path, src)
    r = runner.invoke(app, ["analyze", str(src), "--offline", "--output", str(folder / "отчёт.md")])
    assert r.exit_code == 0, r.output
    assert (folder / "отчёт.md").exists() and (folder / "отчёт.json").exists()
    assert "[8/8] Generating report..." in r.output and "INCOMPLETE ANALYSIS" in r.output


def test_cli_bad_path():
    r = runner.invoke(app, ["analyze", "нет такого файла.pdf", "--offline"])
    assert r.exit_code == 1 and "Файл не найден" in r.output


def test_cli_doctor_hides_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    r = runner.invoke(app, ["doctor"])
    assert FAKE_KEY not in r.output
    assert "задан" in r.output


def test_daily_quota_fails_fast():
    err = classify_api_error(_client_error(
        429, "RESOURCE_EXHAUSTED",
        "You exceeded your current quota. [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}]"))
    assert isinstance(err, LLMQuotaError) and err.retryable is False and "дневная квота" in str(err)
    calls = []

    def daily():
        calls.append(1)
        raise _client_error(429, "RESOURCE_EXHAUSTED", "[{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel'}]")

    with pytest.raises(LLMQuotaError):
        call_with_retries(daily, max_retries=3, sleep=lambda s: None)
    assert len(calls) == 1


def test_fallback_chain_on_overload_and_quota(monkeypatch):
    from types import SimpleNamespace

    from google.genai import errors

    from reqmind.core.schemas import PingResponse
    from reqmind.llm.client import GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("REQMIND_MIN_INTERVAL_S", "0")
    monkeypatch.setenv("REQMIND_MAX_RETRIES", "1")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash,gemini-3.5-flash-lite")
    monkeypatch.setattr("reqmind.llm.client.time.sleep", lambda s: None)
    prov = GeminiProvider(load_settings())
    used = []
    behaviour = {"gemini-3.8-flash": "overloaded", "gemini-3.6-flash": "daily"}

    def generate_content(model, contents, config):
        used.append(model)
        kind = behaviour.get(model)
        if kind == "overloaded":
            raise errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}})
        if kind == "daily":
            raise errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                     "message": "[{'quotaId': 'GenerateRequestsPerDay-FreeTier'}]"}})
        return SimpleNamespace(text='{"ok": true}', usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, thoughts_token_count=0))

    prov._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    assert prov.generate("ping", "s", "p", PingResponse).ok is True
    assert used[-1] == "gemini-3.5-flash-lite" and prov.last_model == "gemini-3.5-flash-lite"
    assert prov.disabled["gemini-3.6-flash"] == float("inf")  # daily quota: skipped for the whole run
    assert prov.disabled["gemini-3.8-flash"] != float("inf")  # overload: paused, tried again later
    # after the pause the primary model is used again
    prov.disabled["gemini-3.8-flash"] = 0
    behaviour.pop("gemini-3.8-flash")
    used.clear()
    assert prov.generate("ping", "s", "p2", PingResponse).ok is True
    assert used == ["gemini-3.8-flash"]
    assert "gemini-3.5-flash-lite (1 запр.)" in prov.describe_model()



def test_cli_positional_report_path(demo_path, tmp_path):
    out = tmp_path / "отчёт по ТЗ.md"
    r = runner.invoke(app, ["analyze", str(demo_path), str(out), "--offline"])
    assert r.exit_code == 0, r.output
    assert out.exists() and out.with_suffix(".json").exists()


def test_llm_cache_saves_tokens_and_resumes(demo_path, tmp_path):
    from reqmind.analysis.pipeline import run_pipeline

    first = FakeProvider()
    first.enable_cache(tmp_path / "cache")
    r1 = run_pipeline(str(demo_path), first, "fake", "fake")
    assert first.calls > 0 and first.cache_hits == 0

    def must_not_be_called(data):
        raise AssertionError("model called despite cache")

    second = FakeProvider({k: must_not_be_called for k in ("extraction", "audit", "cross", "trace",
                                                            "adversarial", "validation")})
    second.enable_cache(tmp_path / "cache")
    r2 = run_pipeline(str(demo_path), second, "fake", "fake")
    assert second.calls == 0 and second.cache_hits == first.calls
    assert [f.problem_type for f in r1.findings] == [f.problem_type for f in r2.findings]


def test_usage_and_cost_in_report(demo_path):
    from reqmind.config import estimate_cost
    from reqmind.reporting.report_builder import MarkdownReport

    prov = FakeProvider()
    prov.record_usage("gemini-3.8-flash", 100_000, 40_000, 10_000)
    cost, note = estimate_cost(prov.usage)
    assert cost == round(0.1 * 0.75 + 0.05 * 3.75, 4)
    res = run_pipeline(str(demo_path), prov, "gemini-3.8-flash", "fake")
    res.run.usage, res.run.cost_estimate_usd, res.run.cost_note = prov.usage, cost, note
    md = MarkdownReport(res).render()
    assert "100 000 / 50 000" in md and "Оценка стоимости прогона" in md
    assert estimate_cost({"unknown-model": {"input": 1, "output": 1, "thinking": 0, "requests": 1}})[0] is None


def test_stage_routing_light_and_main(monkeypatch):
    from types import SimpleNamespace

    from reqmind.core.schemas import PingResponse
    from reqmind.llm.client import GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("REQMIND_MIN_INTERVAL_S", "0")
    monkeypatch.delenv("GEMINI_LIGHT_MODEL", raising=False)
    prov = GeminiProvider(load_settings())
    used = []

    def generate_content(model, contents, config):
        used.append(model)
        return SimpleNamespace(text='{"ok": true}', usage_metadata=None)

    prov._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    prov.generate("audit", "s", "p", PingResponse)
    prov.generate("cross", "s", "p", PingResponse)
    prov.generate("validation", "s", "p", PingResponse)
    assert used == ["gemini-3.6-flash", "gemini-3.8-flash", "gemini-3.8-flash"]


def test_short_report_written_and_covers_task(demo_path, tmp_path):
    res = run_pipeline(str(demo_path), FakeProvider(), "fake-model", "fake")
    md, _ = write_reports(res, tmp_path / "audit_report.md")
    short = (tmp_path / "audit_report_short.md").read_text(encoding="utf-8")
    for part in ("Паспорт прогона", "Сводка", "Список критичных дефектов", "Как агент нарезал требования",
                 "Проверка каждого требования", "Подтверждённые нарушения", "Проверка всего набора", "Итог"):
        assert part in short, part
    assert len(short) < len(md.read_text(encoding="utf-8")) / 2


def test_heavy_stages_wait_longer_for_strong_model(monkeypatch):
    from reqmind.llm.client import HEAVY_STAGE_RETRIES, GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("REQMIND_MAX_RETRIES", "2")
    prov = GeminiProvider(load_settings())
    assert prov._retries_for("gemini-3.6-flash", "validation") == HEAVY_STAGE_RETRIES
    assert prov._retries_for("gemini-3.8-flash", "cross") == HEAVY_STAGE_RETRIES
    assert prov._retries_for("gemini-3.5-flash-lite", "cross") == 2  # last resort: no extra waiting
    assert prov._retries_for("gemini-3.6-flash", "audit") == 2  # bulk stages do not wait


def test_rerun_archives_previous_report(demo_path, tmp_path):
    res = run_pipeline(str(demo_path), FakeProvider(), "fake-model", "fake")
    write_reports(res, tmp_path / "audit_report.md")
    write_reports(res, tmp_path / "audit_report.md")
    hist = tmp_path / "history"
    names = sorted(p.name for p in hist.iterdir())
    assert any(n.startswith("audit_report_") and n.endswith(".json") for n in names)
    assert any(n.startswith("audit_report_short_") for n in names)
    assert (tmp_path / "audit_report.md").exists()


def test_weak_decisive_stages_flagged(monkeypatch):
    from reqmind.llm.client import GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    prov = GeminiProvider(load_settings())
    prov.stage_models = {"audit": {"gemini-3.5-flash-lite": 2}, "validation": {"gemini-3.5-flash-lite": 1}}
    assert prov.weak_decisive_stages() == ["validation"]
