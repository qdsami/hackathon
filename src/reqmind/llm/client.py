"""Gemini provider on the official Google Gen AI SDK (`google-genai`).

* Structured output via JSON schema (with automatic fallback to schema-in-prompt
  if the endpoint refuses the schema).
* Bounded retries with exponential back-off for 429 / 5xx / timeouts / network errors.
* Clear, secret-free error messages.
"""

from __future__ import annotations

import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Type

from pydantic import BaseModel

from reqmind.config import Settings
from reqmind.core.exceptions import (
    LLMAuthError,
    LLMBadRequestError,
    LLMError,
    LLMInvalidResponseError,
    LLMQuotaError,
    LLMTransientError,
)
from reqmind.llm.provider import LLMProvider, schema_hint
from reqmind.utils.logging import get_logger, redact

log = get_logger("reqmind.llm")

MAX_BACKOFF_S = 60.0
OVERLOAD_COOLDOWN_S = 120.0
HEAVY_STAGE_RETRIES = 6  # ~2 min of back-off (2,4,8,16,32,60 s) on overload before the last-resort model


def _retry_delay_from_message(message: str) -> Optional[float]:
    m = re.search(r"retry(?:Delay| in)[\"':\s]*([\d.]+)\s*s", message or "", re.I)
    if m:
        try:
            return min(float(m.group(1)), 65.0)
        except ValueError:
            return None
    return None


def classify_api_error(exc: Exception) -> LLMError:
    """Map SDK / transport exceptions to ReqMind exceptions (messages without secrets)."""
    try:
        from google.genai import errors as genai_errors
    except ImportError:  # pragma: no cover
        genai_errors = None  # type: ignore[assignment]

    text = redact(str(exc))
    code = getattr(exc, "code", None)
    if genai_errors is not None and isinstance(exc, genai_errors.APIError):
        status = str(getattr(exc, "status", "") or "")
        low = text.lower()
        if code in (401, 403) or "api_key_invalid" in low or "api key not valid" in low or status == "PERMISSION_DENIED":
            return LLMAuthError(
                "Gemini отклонил API-ключ или доступ к модели запрещён. Проверьте GEMINI_API_KEY в .env "
                f"и доступность модели. Детали: {text[:300]}"
            )
        if code == 429 or status == "RESOURCE_EXHAUSTED":
            quota_ids = sorted(set(re.findall(r"quotaId['\"]?:\s*['\"]([^'\"]+)", text)))
            daily = any("perday" in q.lower() for q in quota_ids)
            kind = "дневная квота исчерпана" if daily else "превышен лимит частоты запросов"
            err = LLMQuotaError(
                f"Gemini API: {kind} ({', '.join(quota_ids) or 'RESOURCE_EXHAUSTED'}). "
                "Проверьте лимиты: https://ai.dev/rate-limit"
                + (" — дневная квота восстановится позже; можно указать другую модель в GEMINI_MODEL." if daily else "")
            )
            err.retry_after = _retry_delay_from_message(text)  # type: ignore[attr-defined]
            err.daily = daily  # type: ignore[attr-defined]
            if daily:
                err.retryable = False  # waiting minutes will not help
            return err
        if code == 404:
            return LLMBadRequestError(
                "Модель не найдена или недоступна для этого ключа. Укажите другую модель в GEMINI_MODEL "
                f"(см. https://ai.google.dev/gemini-api/docs/models). Детали: {text[:300]}"
            )
        if code is not None and int(code) >= 500:
            overloaded = code == 503 or "high demand" in low or status == "UNAVAILABLE"
            err = LLMTransientError(
                f"Модель Gemini временно перегружена ({code})." if overloaded
                else f"Временная ошибка сервера Gemini ({code}). Детали: {text[:300]}")
            err.overloaded = overloaded  # type: ignore[attr-defined]
            return err
        if code in (408,):
            return LLMTransientError(f"Тайм-аут запроса к Gemini. Детали: {text[:300]}")
        return LLMBadRequestError(f"Gemini отклонил запрос ({code}). Детали: {text[:300]}")

    name = type(exc).__name__.lower()
    if "timeout" in name or isinstance(exc, TimeoutError):
        return LLMTransientError(f"Тайм-аут запроса к Gemini: {text[:200]}")
    if any(k in name for k in ("connect", "network", "remoteprotocol", "readerror", "proxy")) or isinstance(exc, ConnectionError):
        return LLMTransientError(f"Сетевая ошибка при обращении к Gemini: {text[:200]}")
    return LLMError(f"Непредвиденная ошибка Gemini SDK ({type(exc).__name__}): {text[:300]}")


def call_with_retries(fn: Callable[[], Any], max_retries: int, sleep: Optional[Callable[[float], None]] = None,
                      on_retry: Optional[Callable[[int, LLMError, float], None]] = None) -> Any:
    """Run fn(); retry only retryable errors, at most `max_retries` extra times."""
    sleep = sleep or time.sleep  # resolved at call time (testable, patchable)
    attempt = 0
    while True:
        try:
            return fn()
        except LLMError as err:
            mapped = err
        except Exception as exc:  # noqa: BLE001
            mapped = classify_api_error(exc)
        if not mapped.retryable or attempt >= max_retries:
            raise mapped
        delay = getattr(mapped, "retry_after", None) or min(MAX_BACKOFF_S, 2.0 * (2 ** attempt))
        delay = delay + random.uniform(0, 0.5)
        if on_retry:
            on_retry(attempt + 1, mapped, delay)
        sleep(delay)
        attempt += 1


class GeminiProvider(LLMProvider):
    name = "Google Gemini API (google-genai SDK)"

    def __init__(self, settings: Settings, model: Optional[str] = None) -> None:
        super().__init__()
        api_key = settings.require_api_key()
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover
            raise LLMError("Не установлен пакет google-genai (pip install google-genai).") from exc
        self._types = types
        self.model = model or settings.model
        self.settings = settings
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(settings.timeout_s * 1000)),
        )
        fields = getattr(types.GenerateContentConfig, "model_fields", {})
        self._schema_mode = "json_schema" if "response_json_schema" in fields else "schema"
        self._last_call = 0.0
        self.retry_events = 0
        self.primary_model = self.model
        self.light_model = settings.light_model if settings.light_model and settings.light_model != self.model else None
        self.fallback_models: List[str] = [m for m in dict.fromkeys(settings.fallback_models) if m and m != self.model]
        self.disabled: Dict[str, float] = {}  # model -> monotonic time until which it is skipped (inf = whole run)
        self.notes: List[str] = []
        self.last_model = self.model
        self.stage_models: Dict[str, Dict[str, int]] = {}  # stage -> {model: answered requests}

    # -- helpers ---------------------------------------------------------------
    def _config(self, system: str, schema: Dict[str, Any], schema_model: Type[BaseModel]):
        types = self._types
        kwargs: Dict[str, Any] = dict(system_instruction=system, temperature=self.settings.temperature,
                                      response_mime_type="application/json")
        if self._schema_mode == "json_schema":
            kwargs["response_json_schema"] = schema
        elif self._schema_mode == "schema":
            kwargs["response_schema"] = schema_model
        return types.GenerateContentConfig(**kwargs)

    def _throttle(self) -> None:
        gap = self.settings.min_interval_s - (time.monotonic() - self._last_call)
        if gap > 0:
            time.sleep(gap)
        self._last_call = time.monotonic()

    def _once(self, model: str, system: str, prompt: str, schema: Dict[str, Any], schema_model: Type[BaseModel]) -> str:
        self._throttle()
        contents = prompt
        if self._schema_mode == "prompt":
            contents = prompt + "\n\n### JSON SCHEMA ОТВЕТА\n" + schema_hint(schema)
        response = self._client.models.generate_content(
            model=model, contents=contents, config=self._config(system, schema, schema_model)
        )
        meta = getattr(response, "usage_metadata", None)
        if meta is not None:
            self.record_usage(model, getattr(meta, "prompt_token_count", 0) or 0,
                              getattr(meta, "candidates_token_count", 0) or 0,
                              getattr(meta, "thoughts_token_count", 0) or 0)
        text = getattr(response, "text", None)
        if not text:
            reason = ""
            try:
                reason = str(response.candidates[0].finish_reason)
            except Exception:  # noqa: BLE001
                reason = str(getattr(response, "prompt_feedback", "") or "")
            raise LLMInvalidResponseError(f"Модель вернула пустой ответ (finish_reason={reason or 'неизвестно'}).")
        return text

    def model_for_stage(self, stage: str) -> str:
        from reqmind.config import HEAVY_STAGES

        if self.light_model and stage not in HEAVY_STAGES:
            return self.light_model
        return self.model

    def _candidates(self, stage: str = "") -> List[str]:
        now = time.monotonic()
        first = self.model_for_stage(stage)
        if first == self.model:
            chain = [self.model] + self.fallback_models
        else:  # light stages never spend the main model's quota
            chain = [first] + [m for m in self.fallback_models if m != first]
        alive = [m for m in chain if self.disabled.get(m, 0.0) <= now]
        return alive or [chain[-1]]

    def _retries_for(self, model: str, stage: str) -> int:
        """Decisive stages wait longer for a strong model before falling back to the lightest one."""
        from reqmind.config import HEAVY_STAGES

        last_resort = self.fallback_models[-1] if self.fallback_models else None
        if stage in HEAVY_STAGES and model != last_resort:
            return max(self.settings.max_retries, HEAVY_STAGE_RETRIES)
        return self.settings.max_retries

    def _call_model(self, model: str, stage: str, system: str, prompt: str, schema: Dict[str, Any],
                    schema_model: Type[BaseModel]) -> str:
        def on_retry(n: int, err: LLMError, delay: float) -> None:
            self.retry_events += 1
            log.warning("[%s] %s: повтор %d через %.1f с: %s", stage, model, n, delay, err)

        try:
            return call_with_retries(lambda: self._once(model, system, prompt, schema, schema_model),
                                     self._retries_for(model, stage), on_retry=on_retry)
        except LLMBadRequestError as err:
            # The endpoint may refuse a schema feature -> retry once with schema in the prompt.
            if self._schema_mode != "prompt" and "schema" in str(err).lower():
                log.warning("Схема отклонена API, переключаюсь на режим schema-in-prompt")
                self._schema_mode = "prompt"
                return call_with_retries(lambda: self._once(model, system, prompt, schema, schema_model),
                                         self.settings.max_retries, on_retry=on_retry)
            raise

    def _raw_generate(self, stage: str, system: str, prompt: str, schema: Dict[str, Any],
                      schema_model: Type[BaseModel]) -> str:
        """Try the primary model, then the fallback chain. A temporarily overloaded model is
        paused for OVERLOAD_COOLDOWN_S and tried again later; a model with an exhausted daily
        quota (or unknown to the key) is skipped for the rest of the run."""
        last_err: Optional[LLMError] = None
        for model in self._candidates(stage):
            try:
                text = self._call_model(model, stage, system, prompt, schema, schema_model)
                self.last_model = model
                per_stage = self.stage_models.setdefault(stage, {})
                per_stage[model] = per_stage.get(model, 0) + 1
                return text
            except (LLMTransientError, LLMQuotaError, LLMBadRequestError) as err:
                if isinstance(err, LLMBadRequestError) and "не найдена" not in str(err):
                    raise
                permanent = bool(getattr(err, "daily", False)) or isinstance(err, LLMBadRequestError)
                self.disabled[model] = float("inf") if permanent else time.monotonic() + OVERLOAD_COOLDOWN_S
                note = (f"{model}: " + ("недоступна до конца прогона" if permanent
                                        else f"временно перегружена, пауза {OVERLOAD_COOLDOWN_S:.0f} с")
                        + f" ({str(err)[:120]})")
                self.notes.append(note)
                log.warning("Резервная модель: %s", note)
                last_err = err
        assert last_err is not None
        raise last_err

    def weak_decisive_stages(self) -> List[str]:
        """Decisive stages (consistency, validation) answered by the last-resort model."""
        from reqmind.config import HEAVY_STAGES

        last = self.fallback_models[-1] if self.fallback_models else None
        if not last or last in (self.model, self.light_model):
            return []
        return [st for st in HEAVY_STAGES if self.stage_models.get(st, {}).get(last)]

    @property
    def switch_note(self) -> Optional[str]:
        return "; ".join(dict.fromkeys(self.notes)) if self.notes else None

    def describe_model(self) -> str:
        used = {m: u["requests"] for m, u in self.usage.items() if u["requests"]}
        routing = (f"основная {self.primary_model} (сверка набора, валидация)"
                   + (f", лёгкая {self.light_model} (остальные этапы)" if self.light_model else ""))
        if not used:
            return routing
        return ", ".join(f"{m} ({n} запр.)" for m, n in used.items()) + f" — {routing}"

    def ping(self) -> str:
        """Tiny request used by `doctor --online` to validate key + model."""
        from reqmind.core.schemas import PingResponse

        res = self.generate("ping", "Ответь строго JSON по схеме.", 'Верни {"ok": true}.', PingResponse)
        return "ok" if res.ok else "unexpected"
