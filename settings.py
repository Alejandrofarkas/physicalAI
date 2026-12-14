"""Configuration read from environment variables. No secrets live in the repo."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None
    cheap_model: str | None
    strong_model: str | None
    escalation_lo: float
    escalation_hi: float
    budget_usd_per_batch: float


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


def load_settings() -> Settings:
    return Settings(
        anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY") or None,
        cheap_model=os.environ.get("CHEAP_MODEL") or None,
        strong_model=os.environ.get("STRONG_MODEL") or None,
        escalation_lo=_float("ESCALATION_LO", 0.15),
        escalation_hi=_float("ESCALATION_HI", 0.5),
        budget_usd_per_batch=_float("BUDGET_USD_PER_BATCH", 5.0),
    )


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader (no extra dependency). Existing environment variables win."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, _, value = line.partition("=")
                    os.environ.setdefault(key.strip(), value.strip())
    except FileNotFoundError:
        pass
