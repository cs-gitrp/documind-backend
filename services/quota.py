"""
Daily budgets for the free resources DocuMind runs on (docs/product/TRD.md §5.3).

Every free tier has a daily cap: Groq/Gemini/OpenRouter tokens, Groq Whisper audio seconds,
ZeroGPU seconds. Interactive chat must keep working when background work (briefs, maps,
audio overviews, live evals) is busy, so background jobs may only use a share of each
budget (BACKGROUND_SHARE); interactive calls may use all of it.

Usage is counted in the same `usage_counters` table as the fair-use limits (keys
"quota:<resource>"), so it survives restarts and resets at 00:00 UTC. Budgets are
deliberately below the providers' real caps and configurable: QUOTA_<RESOURCE>=n, with
the resource name upper-cased and ':' / '-' as '_' (e.g. QUOTA_TOKENS_GROQ=250000).
"""

from __future__ import annotations

import datetime
import logging
import os

from sqlalchemy import text

from models.database import SessionLocal

logger = logging.getLogger(__name__)

# Defaults sit under the free tiers as of Dec 2026 (re-check: providers change them).
DEFAULT_BUDGETS: dict[str, int] = {
    "tokens:groq": 300_000,        # gpt-oss-20b + 120b daily token caps, combined, with headroom
    "tokens:gemini": 1_000_000,
    "tokens:openrouter": 200_000,
    "audio_seconds": 25_000,       # Groq Whisper: 28,800 audio-seconds/day
    "gpu_seconds": 240,            # ZeroGPU: ~300 s/day measured on the free account (TRD §3)
    "images": 40,                  # Visuals 2 illustrations a day (QUOTA_IMAGES overrides)
}
BACKGROUND_SHARE = float(os.getenv("QUOTA_BACKGROUND_SHARE", "0.6"))


def _env_name(resource: str) -> str:
    return "QUOTA_" + resource.upper().replace(":", "_").replace("-", "_")


def budget(resource: str) -> int | None:
    """Daily budget, or None for resources we don't meter."""
    env = os.getenv(_env_name(resource))
    if env:
        return int(env)
    return DEFAULT_BUDGETS.get(resource)


def _today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


def used(resource: str) -> int:
    db = SessionLocal()
    try:
        row = db.execute(text("SELECT count FROM usage_counters WHERE day=:d AND key=:k"),
                         {"d": _today(), "k": f"quota:{resource}"}).fetchone()
    finally:
        db.close()
    return int(row[0]) if row else 0


def add(resource: str, amount: float) -> None:
    """Record usage. Never raises: metering must not break a request."""
    n = int(round(amount))
    if n <= 0:
        return
    try:
        db = SessionLocal()
        try:
            db.execute(text(
                "INSERT INTO usage_counters (day, key, count) VALUES (:d, :k, :n) "
                "ON CONFLICT(day, key) DO UPDATE SET count = usage_counters.count + :n"
            ), {"d": _today(), "k": f"quota:{resource}", "n": n})
            db.commit()
        finally:
            db.close()
    except Exception as e:  # noqa: BLE001
        logger.warning("quota: could not record %s %s: %s", amount, resource, e)


def allow(resource: str, amount: float = 0, background: bool = False) -> bool:
    """Would spending `amount` more stay within today's budget (or its background share)?"""
    cap = budget(resource)
    if cap is None:
        return True
    limit = cap * (BACKGROUND_SHARE if background else 1.0)
    return used(resource) + amount <= limit


def allow_tokens(amount: float, background: bool = False) -> bool:
    """Tokens can be served by any enabled provider (the router falls back), so allow if any has room."""
    from services.llm_router import enabled_providers

    providers = enabled_providers() or ["groq"]
    return any(allow(f"tokens:{'groq' if p == 'distill' else p}", amount, background) for p in providers)


def snapshot() -> dict:
    """Today's usage per resource, for /api/features and /health. No secrets, just numbers."""
    out = {}
    for resource in DEFAULT_BUDGETS:
        cap = budget(resource)
        u = used(resource)
        out[resource] = {"used": u, "budget": cap, "left_pct": round(100 * max(0, cap - u) / cap) if cap else None}
    return out
