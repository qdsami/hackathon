# Примеры отчётов ReqMind AI

**Все файлы в этой папке получены на СИНТЕТИЧЕСКОМ тестовом документе `examples/demo_requirements.md`.
Это не результат проверки документа организаторов.**

* `demo_offline_report.md` / `_short.md` / `.json` — запуск `--offline` (без Gemini API): только программные
  проверки (ссылки, дубликаты, повторные ID, лексика, полнота документа, кандидаты на конфликт). Статус честно
  равен `INCOMPLETE ANALYSIS`, потому что LLM-этапы не выполнялись.

Полный отчёт с LLM-этапами:

```powershell
python -m reqmind analyze "examples\demo_requirements.md" "examples\sample_reports\demo_full_report.md"
```
