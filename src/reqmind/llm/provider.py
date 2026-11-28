"""Provider-agnostic LLM interface with schema validation and repair loop."""

from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from reqmind.core.exceptions import LLMInvalidResponseError

T = TypeVar("T", bound=BaseModel)

MAX_REPAIR_ATTEMPTS = 2


def clean_schema(model: Type[BaseModel]) -> Dict[str, Any]:
    """Pydantic JSON schema -> self-contained schema (no $ref/$defs, no defaults)."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node["$ref"].split("/")[-1]
                merged = dict(defs.get(ref, {}))
                merged.update({k: v for k, v in node.items() if k != "$ref"})
                return walk(merged)
            out = {}
            for k, v in node.items():
                if k in ("default", "title"):
                    continue
                out[k] = walk(v)
            if out.get("type") == "object" and "properties" in out:
                out.setdefault("required", list(out["properties"].keys()))
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


def extract_json(text: str) -> str:
    """Strip markdown fences / surrounding prose; return the outermost JSON object."""
    t = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("в ответе нет JSON-объекта")
    return t[start:end + 1]


class LLMProvider(ABC):
    """Every concrete provider implements `_raw_generate` (returns raw text)."""

    name: str = "abstract"
    model: str = ""

    def __init__(self) -> None:
        self.calls = 0
        self.calls_by_stage: Dict[str, int] = {}
        self.cache_dir: Optional[Path] = None  # set by enable_cache()
        self.cache_hits = 0
        # token usage per model: {"input": n, "output": n, "thinking": n, "requests": n}
        self.usage: Dict[str, Dict[str, int]] = {}

    def record_usage(self, model: str, input_tokens: int, output_tokens: int, thinking_tokens: int) -> None:
        u = self.usage.setdefault(model, {"input": 0, "output": 0, "thinking": 0, "requests": 0})
        u["input"] += int(input_tokens or 0)
        u["output"] += int(output_tokens or 0)
        u["thinking"] += int(thinking_tokens or 0)
        u["requests"] += 1

    # -- response cache ----------------------------------------------------------
    def enable_cache(self, directory: Path) -> None:
        """Store validated answers on disk. A repeated run of the same document (same model, prompts,
        schema) costs no tokens; an interrupted run resumes from the last completed request."""
        directory.mkdir(parents=True, exist_ok=True)
        self.cache_dir = directory

    def model_for_stage(self, stage: str) -> str:
        """Model requested for a stage (providers may route stages to different models)."""
        return self.model

    def _cache_path(self, stage: str, system: str, prompt: str, schema: Dict[str, Any]) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        key = json.dumps([self.model_for_stage(stage), stage, system, prompt, schema], ensure_ascii=False,
                         sort_keys=True)
        return self.cache_dir / f"{stage}-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]}.json"

    @abstractmethod
    def _raw_generate(self, stage: str, system: str, prompt: str, schema: Dict[str, Any],
                      schema_model: Type[BaseModel]) -> str:
        """Single request to the model. Must raise reqmind LLM* exceptions on failure."""

    def generate(self, stage: str, system: str, prompt: str, schema_model: Type[T]) -> T:
        """Structured call: validates output against `schema_model`, asks the model to
        repair malformed output a limited number of times, never invents a result."""
        schema = clean_schema(schema_model)
        cache_path = self._cache_path(stage, system, prompt, schema)
        if cache_path is not None and cache_path.exists():
            try:
                result = schema_model.model_validate_json(cache_path.read_text(encoding="utf-8"))
                self.cache_hits += 1
                return result
            except (ValidationError, ValueError, OSError):
                pass  # stale/corrupted entry -> ask the model again
        current_prompt = prompt
        errors: List[str] = []
        for attempt in range(MAX_REPAIR_ATTEMPTS + 1):
            self.calls += 1
            self.calls_by_stage[stage] = self.calls_by_stage.get(stage, 0) + 1
            try:
                raw = self._raw_generate(stage, system, current_prompt, schema, schema_model)
            except LLMInvalidResponseError as exc:  # e.g. empty answer — counts as a failed attempt
                errors.append(str(exc)[:200])
                continue
            try:
                result = schema_model.model_validate_json(extract_json(raw))
            except (ValidationError, ValueError, json.JSONDecodeError) as exc:
                short = str(exc).splitlines()[0][:300]
                errors.append(short)
                current_prompt = (
                    prompt
                    + "\n\n### ИСПРАВЛЕНИЕ ФОРМАТА\nПредыдущий ответ не прошёл проверку схемы: "
                    + short
                    + "\nВерни ТОЛЬКО один JSON-объект, строго соответствующий схеме. Не меняй содержание анализа."
                )
                continue
            answered_by = getattr(self, "last_model", None)
            if cache_path is not None and answered_by in (None, self.model_for_stage(stage)):  # no fallback answers
                try:
                    cache_path.write_text(result.model_dump_json(), encoding="utf-8")
                except OSError:
                    pass
            return result
        raise LLMInvalidResponseError(
            f"Этап «{stage}»: ответ модели не соответствует схеме после {MAX_REPAIR_ATTEMPTS + 1} попыток "
            f"({'; '.join(errors)[:500]})"
        )

    def describe(self) -> str:
        return f"{self.name} / {self.model}"


class NullProvider(LLMProvider):
    """Used in --offline mode: any LLM call is a programming error."""

    name = "none (offline)"
    model = "—"

    def _raw_generate(self, stage, system, prompt, schema, schema_model) -> str:  # pragma: no cover
        raise RuntimeError("LLM is disabled in offline mode")


def schema_hint(schema: Dict[str, Any]) -> str:
    return json.dumps(schema, ensure_ascii=False)
