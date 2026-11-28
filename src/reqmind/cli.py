"""Command line interface (Typer + Rich)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from reqmind import __version__
from reqmind.config import estimate_cost, load_settings
from reqmind.core.exceptions import (
    ConfigError,
    DocumentError,
    LLMAuthError,
    LLMError,
    MissingAPIKeyError,
)
from reqmind.core.models import ReadinessStatus

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="ReqMind AI — evidence-based анализ качества документов требований.")
console = Console(highlight=False)

READINESS_STYLE = {
    ReadinessStatus.READY: "bold green",
    ReadinessStatus.READY_WITH_RESERVATIONS: "bold yellow",
    ReadinessStatus.NOT_READY: "bold red",
    ReadinessStatus.INCOMPLETE_ANALYSIS: "bold magenta",
}


def _banner() -> None:
    console.print(f"[bold cyan]ReqMind AI[/] v{__version__}")
    console.print("Evidence-based Requirements Analysis\n")


@app.command()
def analyze(
    input_path: str = typer.Argument(..., metavar="DOCUMENT", help="Путь к документу (PDF, DOCX, TXT, MD)."),
    report: Optional[Path] = typer.Argument(None, metavar="[REPORT]",
                                            help="Путь файла отчёта (.md). То же, что --output."),
    output: Path = typer.Option(Path("reports/audit_report.md"), "--output", "-o",
                                help="Путь Markdown-отчёта; JSON сохраняется рядом с тем же именем."),
    model: Optional[str] = typer.Option(None, "--model", help="Переопределить GEMINI_MODEL для этого запуска."),
    offline: bool = typer.Option(False, "--offline",
                                 help="Без LLM: только программные проверки. Статус будет INCOMPLETE ANALYSIS."),
    ocr: bool = typer.Option(True, "--ocr/--no-ocr", help="Распознавать сканированные страницы PDF (нужен Tesseract)."),
    cache: bool = typer.Option(True, "--cache/--no-cache",
                               help="Кэш ответов модели: повторный прогон того же документа не тратит токены."),
) -> None:
    """Проверить документ требований и сформировать отчёт."""
    from reqmind.analysis.pipeline import run_pipeline
    from reqmind.reporting.report_builder import summary, write_reports

    _banner()
    if report is not None:
        output = report
    settings = load_settings()
    provider = None
    try:
        if not offline:
            from reqmind.llm.client import GeminiProvider

            provider = GeminiProvider(settings, model=model)
            provider_label, model_label = GeminiProvider.name, provider.model
            if cache:
                cache_dir = Path(settings.cache_dir)
                provider.enable_cache(cache_dir if cache_dir.is_absolute() else Path.cwd() / cache_dir)
        else:
            provider_label, model_label = "нет (offline)", "—"
    except MissingAPIKeyError as exc:
        console.print(Panel(str(exc), title="Configuration error", border_style="red"))
        raise typer.Exit(2)
    except (ConfigError, LLMError) as exc:
        console.print(f"[red]Ошибка конфигурации:[/] {exc}")
        raise typer.Exit(2)

    def progress(i: int, total: int, label: str) -> None:
        console.print(f"[dim][{i}/{total}][/] {label}")

    try:
        result = run_pipeline(input_path, provider, model_label=model_label, provider_label=provider_label,
                              ocr=ocr, progress=progress, temperature=settings.temperature)
        if provider is not None:
            result.run.cache_hits = provider.cache_hits
            result.run.usage = provider.usage
            result.run.cost_estimate_usd, result.run.cost_note = estimate_cost(provider.usage)
        if provider is not None and hasattr(provider, "describe_model"):
            result.run.model = provider.describe_model()
        weak = provider.weak_decisive_stages() if provider is not None and hasattr(provider, "weak_decisive_stages") else []
        if weak:
            result.document.warnings.insert(0, (
                "КАЧЕСТВО: решающие этапы (" + ", ".join({"cross": "сверка набора", "validation": "проверка замечаний"}
                                                       .get(x, x) for x in weak)
                + ") выполнены лёгкой резервной моделью, потому что сильные модели недоступны (перегрузка или дневная "
                "квота). Отчёт может пропускать противоречия — повторите прогон, когда сильная модель доступна "
                "(благодаря кэшу будут повторены только эти этапы)."))
        if provider is not None and getattr(provider, "switch_note", None):
            result.document.warnings.append("Смена модели во время анализа: " + provider.switch_note)
        md, js = write_reports(result, output if output.is_absolute() else Path.cwd() / output)
    except DocumentError as exc:
        console.print(f"\n[red]Ошибка документа:[/] {exc}")
        raise typer.Exit(1)
    except LLMAuthError as exc:
        console.print(f"\n[red]Ошибка доступа к Gemini API:[/] {exc}")
        raise typer.Exit(3)
    except LLMError as exc:
        console.print(f"\n[red]Ошибка Gemini API:[/] {exc}")
        raise typer.Exit(3)
    except ValueError as exc:
        console.print(f"\n[red]Ошибка:[/] {exc}")
        raise typer.Exit(1)

    s = summary(result)
    console.print("\n[bold]Analysis completed.[/]\n")
    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_row("Requirements", str(s["requirements_total"]))
    t.add_row("Confirmed findings", f"[bold]{s['confirmed_findings']}[/]")
    t.add_row("Critical", str(s["critical"]))
    t.add_row("High", str(s["high"]))
    t.add_row("Medium", str(s["medium"]))
    t.add_row("Low", str(s["low"]))
    t.add_row("Needs review", str(s["needs_review"]))
    t.add_row("Rejected", str(s["rejected"]))
    t.add_row("Readiness", f"[{READINESS_STYLE[result.readiness]}]{result.readiness.value}[/]")
    if provider is not None and provider.usage:
        tin = sum(u["input"] for u in provider.usage.values())
        tout = sum(u["output"] + u["thinking"] for u in provider.usage.values())
        t.add_row("Tokens in / out", f"{tin:,} / {tout:,}".replace(",", " "))
        if result.run.cost_estimate_usd is not None:
            t.add_row("Est. cost (paid tier)", f"${result.run.cost_estimate_usd:.3f}")
    if provider is not None:
        t.add_row("LLM calls", str(provider.calls) + (f" (+{provider.cache_hits} from cache)" if provider.cache_hits else ""))
    console.print(t)
    for st in result.stages:
        if st.state.value in ("FAILED", "DEGRADED"):
            console.print(f"[yellow]⚠ {st.name}: {st.state.value} — {st.detail[:200]}[/]")
    for wmsg in result.document.warnings[:5]:
        console.print(f"[yellow]⚠ {wmsg}[/]")
    from reqmind.reporting.report_builder import short_path

    console.print(f"\nReport:\n{md}\n{short_path(md)}  (краткий, для жюри)\n{js}")


@app.command()
def doctor(online: bool = typer.Option(False, "--online", help="Сделать один тестовый запрос к Gemini API."),
           model: Optional[str] = typer.Option(None, "--model")) -> None:
    """Проверить готовность приложения к запуску (ключ не выводится)."""
    _banner()
    ok = True
    t = Table(title="ReqMind AI doctor", show_lines=False)
    t.add_column("Проверка")
    t.add_column("Результат")

    py_ok = sys.version_info >= (3, 11)
    ok &= py_ok
    t.add_row("Python ≥ 3.11", ("[green]OK[/] " if py_ok else "[red]FAIL[/] ") + sys.version.split()[0])

    for mod, pkg in (("google.genai", "google-genai"), ("pymupdf", "pymupdf"), ("docx", "python-docx"),
                     ("typer", "typer"), ("rich", "rich"), ("pydantic", "pydantic"), ("dotenv", "python-dotenv"),
                     ("networkx", "networkx")):
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "") or getattr(m, "VersionBind", "")
            t.add_row(f"Пакет {pkg}", f"[green]OK[/] {ver}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            t.add_row(f"Пакет {pkg}", f"[red]FAIL[/] {type(exc).__name__}: pip install {pkg}")

    from reqmind.ingestion.pdf_parser import ocr_status

    ocr_ok, ocr_detail = ocr_status()
    t.add_row("OCR для сканов (необязательно)", ("[green]OK[/] " if ocr_ok else "[yellow]нет[/] ") + ocr_detail)

    try:
        settings = load_settings()
    except ConfigError as exc:
        settings = None
        ok = False
        t.add_row("Настройки .env", f"[red]FAIL[/] {exc}")
    if settings is not None:
        t.add_row(".env", f"[green]найден[/] {settings.env_file}" if settings.env_file
                  else "[yellow]не найден[/] — скопируйте .env.example в .env")
        if settings.has_api_key:
            t.add_row("GEMINI_API_KEY", "[green]задан[/] (значение скрыто)")
        else:
            ok = False
            t.add_row("GEMINI_API_KEY", "[red]FAIL[/] не задан — откройте .env и вставьте ключ")
        chosen = model or settings.model
        t.add_row("Модель", f"{chosen}" + ("" if settings.model_from_env or model else " (по умолчанию; можно задать GEMINI_MODEL)")
                  + (f"; лёгкая для массовых этапов: {settings.light_model}" if settings.light_model else "")
                  + (f"; резервные: {', '.join(settings.fallback_models)}" if settings.fallback_models else ""))
        t.add_row("Тайм-аут / повторы / пауза", f"{settings.timeout_s:.0f} с / {settings.max_retries} / {settings.min_interval_s} с")
    try:
        probe = Path.cwd() / "reports"
        probe.mkdir(exist_ok=True)
        test = probe / ".write_test"
        test.write_text("ok", encoding="utf-8")
        test.unlink()
        t.add_row("Запись в папку reports", "[green]OK[/]")
    except OSError as exc:
        ok = False
        t.add_row("Запись в папку reports", f"[red]FAIL[/] {exc}")

    if online and settings is not None and settings.has_api_key:
        try:
            from reqmind.llm.client import GeminiProvider

            prov = GeminiProvider(settings, model=model)
            prov.ping()
            t.add_row("Запрос к Gemini API", f"[green]OK[/] отвечает {prov.last_model}"
                      + (f" (основная {prov.primary_model}: {prov.switch_note[:120]})" if prov.switch_note else ""))
        except LLMError as exc:
            ok = False
            t.add_row("Запрос к Gemini API", f"[red]FAIL[/] {str(exc)[:300]}")
    elif online:
        t.add_row("Запрос к Gemini API", "[yellow]пропущен[/] — нет ключа")
    else:
        t.add_row("Запрос к Gemini API", "не выполнялся (добавьте --online)")

    console.print(t)
    if ok:
        console.print("\n[bold green]Готово к запуску.[/]")
    else:
        console.print("\n[bold red]Есть проблемы — исправьте пункты FAIL.[/]")
        raise typer.Exit(1)


@app.command()
def ui(port: int = typer.Option(8501, "--port", help="Порт веб-интерфейса.")) -> None:
    """Открыть веб-интерфейс (Streamlit) в браузере."""
    import subprocess

    try:
        import streamlit  # noqa: F401
    except ImportError:
        console.print("[red]Не установлен Streamlit.[/] Выполните: pip install -e \".[ui]\"")
        raise typer.Exit(1)
    import socket
    import webbrowser

    url = f"http://localhost:{port}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        already_running = sock.connect_ex(("127.0.0.1", port)) == 0
    if already_running:  # interface is already up -> just open it
        console.print(f"Интерфейс уже запущен: {url} — открываю в браузере.")
        webbrowser.open(url)
        return
    app_path = Path(__file__).parent / "ui" / "app.py"
    console.print(f"Веб-интерфейс: {url}  (не закрывайте это окно; остановить — Ctrl+C)")
    import time

    # headless: no interactive "Welcome to Streamlit / e-mail" prompt; we open the browser ourselves
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false"])
    for _ in range(60):  # wait up to ~30 s for the server
        time.sleep(0.5)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                webbrowser.open(url)
                break
        if proc.poll() is not None:
            break
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()


@app.command()
def version() -> None:
    """Показать версию."""
    console.print(f"ReqMind AI {__version__}")

