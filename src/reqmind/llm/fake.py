"""Fake/mock LLM provider for automated tests — no network, no API key, no quota.

It reads the JSON payload between <document_data> tags, passes it to a per-stage
handler and returns the handler's answer as raw text (so the real schema
validation + repair loop is exercised). Handlers may also raise exceptions to
simulate API failures.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Type, Union

from pydantic import BaseModel

from reqmind.analysis.rule_checks import heuristic_category
from reqmind.core.models import INDIVIDUAL_CRITERIA, REQUIREMENT_CATEGORIES
from reqmind.llm.prompts import DATA_CLOSE, DATA_OPEN
from reqmind.llm.provider import LLMProvider
from reqmind.utils.text_utils import detect_leading_id

Handler = Callable[[dict], Union[dict, str]]


def parse_payload(prompt: str) -> Any:
    start = prompt.find(DATA_OPEN)
    end = prompt.find(DATA_CLOSE, start)
    if start < 0 or end < 0:
        return {}
    return json.loads(prompt[start + len(DATA_OPEN):end])


# --- default, "reasonable" behaviour -------------------------------------------
def default_extraction(data: List[dict]) -> dict:
    items = []
    for s in data:
        lead = detect_leading_id(s["text"])
        cat = heuristic_category(s["text"], bool(lead), table_header=s.get("table_header", ""),
                                 section=s.get("section", ""))
        items.append({"segment_id": s["id"], "category": cat.value,
                      "requirement_text": s["text"] if cat in REQUIREMENT_CATEGORIES else "",
                      "original_id": lead or "", "contains_instruction_to_ai": False})
    return {"items": items}


def default_audit(data: dict) -> dict:
    return {"items": [{
        "requirement_id": r["id"],
        "assessments": [{"criterion": c.value, "verdict": "PASS", "comment": "ок"} for c in INDIVIDUAL_CRITERIA],
        "issues": [],
        "overall": "Требование сформулировано корректно.",
    } for r in data["requirements"]]}


def default_cross(data: dict) -> dict:
    return {"relations": [], "issues": []}


def default_trace(data: dict) -> dict:
    return {"relations": [], "chains": [], "flow_gaps": [], "set_assessment": []}


def default_adversarial(data: dict) -> dict:
    return {"scenarios": []}


def default_validation(data: dict) -> dict:
    return {"items": [{
        "finding_id": f["finding_id"], "quote_relates_to_requirement": True, "quote_supports_violation": True,
        "context_preserved": True, "is_speculation": False, "duplicate_of": "", "verdict": "CONFIRMED",
        "adjusted_severity": f["claimed_severity"], "reasoning": "fake: подтверждено",
    } for f in data["findings"]]}


DEFAULTS: Dict[str, Handler] = {
    "extraction": default_extraction,
    "audit": default_audit,
    "cross": default_cross,
    "trace": default_trace,
    "adversarial": default_adversarial,
    "validation": default_validation,
    "ping": lambda data: {"ok": True},
}


class FakeProvider(LLMProvider):
    name = "fake (tests)"

    def __init__(self, handlers: Optional[Dict[str, Handler]] = None, model: str = "fake-model") -> None:
        super().__init__()
        self.model = model
        self.handlers = dict(DEFAULTS)
        self.handlers.update(handlers or {})
        self.prompts: List[Dict[str, str]] = []

    def _raw_generate(self, stage: str, system: str, prompt: str, schema: Dict[str, Any],
                      schema_model: Type[BaseModel]) -> str:
        self.prompts.append({"stage": stage, "system": system, "prompt": prompt})
        handler = self.handlers[stage]
        out = handler(parse_payload(prompt))
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
