"""Configuration loaded from environment / local .env file.

The API key is read ONLY from the environment (populated from .env by python-dotenv).
It is never logged, printed or written to reports.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import find_dotenv, load_dotenv

from reqmind.core.exceptions import ConfigError, MissingAPIKeyError

# Latest stable Flash model per https://ai.google.dev/gemini-api/docs/models (checked 2026-11-26).
# Override with GEMINI_MODEL in .env (e.g. gemini-3.5-flash-lite for a lighter quota footprint).
DEFAULT_MODEL = "gemini-3.8-flash"
# Fallback chain, tried in order when the primary model is overloaded (503) or out of quota.
DEFAULT_FALLBACK_MODELS = ("gemini-3.6-flash", "gemini-3.5-flash-lite")
# Lighter model for high-volume stages (extraction, audit, traceability, Devil's Advocate). The main model
# (GEMINI_MODEL) is spent only on the decisive stages: set consistency and independent validation.
DEFAULT_LIGHT_MODEL = "gemini-3.6-flash"
HEAVY_STAGES = ("cross", "validation", "ping")

# Paid-tier list prices, USD per 1M tokens (input, output incl. thinking), checked 2026-11-26.
# Used only to ESTIMATE the cost of a run in the report; the free tier is not billed.
MODEL_PRICES_USD = {
    "gemini-3.8-flash": (0.75, 3.75),  # introductory rate until 2026-12-31
}

PLACEHOLDER_KEYS = {"", "PASTE_YOUR_API_KEY_HERE", "your-key-here", "sk-your-key-here",
                    "your_gemini_api_key_here"}  # the last one is the organizers' .env.example value


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"Переменная {name} должна быть числом, получено: {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, default))


@dataclass
class Settings:
    api_key: Optional[str] = field(default=None, repr=False)  # repr=False: never shows up in logs
    model: str = DEFAULT_MODEL
    model_from_env: bool = False
    fallback_models: tuple = DEFAULT_FALLBACK_MODELS
    light_model: Optional[str] = DEFAULT_LIGHT_MODEL
    timeout_s: float = 120.0
    max_retries: int = 3
    min_interval_s: float = 4.0  # pause between requests (free-tier rate limits)
    temperature: float = 0.0
    cache_dir: str = ".reqmind_cache"
    env_file: Optional[str] = None

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key) and self.api_key not in PLACEHOLDER_KEYS

    def require_api_key(self) -> str:
        if not self.has_api_key:
            raise MissingAPIKeyError()
        return self.api_key  # type: ignore[return-value]


def load_settings(env_file: Optional[Path] = None) -> Settings:
    """Read settings. Looks for .env in the current directory and its parents."""
    path = str(env_file) if env_file else find_dotenv(usecwd=True)
    if path:
        load_dotenv(path, override=False)
    model_env = os.getenv("GEMINI_MODEL", "").strip()
    fallback_env = os.getenv("GEMINI_FALLBACK_MODEL")
    if fallback_env is None:
        fallback = DEFAULT_FALLBACK_MODELS
    else:  # comma-separated list; an empty value disables the fallback
        fallback = tuple(m.strip() for m in fallback_env.split(",") if m.strip())
    return Settings(
        api_key=os.getenv("GEMINI_API_KEY", "").strip() or None,
        model=model_env or DEFAULT_MODEL,
        model_from_env=bool(model_env),
        fallback_models=fallback,
        light_model=(DEFAULT_LIGHT_MODEL if os.getenv("GEMINI_LIGHT_MODEL") is None
                     else (os.getenv("GEMINI_LIGHT_MODEL", "").strip() or None)),
        cache_dir=os.getenv("REQMIND_CACHE_DIR", "").strip() or ".reqmind_cache",
        timeout_s=_env_float("REQMIND_TIMEOUT_S", 120.0),
        max_retries=max(0, min(_env_int("REQMIND_MAX_RETRIES", 3), 8)),
        min_interval_s=max(0.0, _env_float("REQMIND_MIN_INTERVAL_S", 4.0)),
        env_file=path or None,
    )


def estimate_cost(usage):
    """Estimated paid-tier cost of the run (the free tier is not billed)."""
    total, unknown = 0.0, []
    for model, u in usage.items():
        price = MODEL_PRICES_USD.get(model)
        if price is None:
            unknown.append(model)
            continue
        total += u["input"] / 1e6 * price[0] + (u["output"] + u["thinking"]) / 1e6 * price[1]
    note = "оценка по ценам платного тарифа; на бесплатном тарифе оплата не взимается"
    if unknown:
        note += "; цена не известна для: " + ", ".join(unknown)
    priced = [m for m in usage if m in MODEL_PRICES_USD]
    return (round(total, 4) if priced else None), note
