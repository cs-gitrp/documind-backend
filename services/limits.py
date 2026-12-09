"""
Fair-use daily limits for the public demo.

Accounts are intentionally out of scope (anonymous per-browser client ids keep the demo
one-click), so abuse protection is a per-client and per-IP daily cap on the actions
that spend free-tier quota: LLM answers and document uploads. Counters live in the
database, so they survive restarts (the database is persisted, see persistence.py).

Limits are generous for a real visitor and configurable via env; LIMITS_ENABLED=0
turns them off (tests, local development).
"""

from __future__ import annotations

import datetime
import os

from fastapi import HTTPException
from sqlalchemy import text

from models.database import SessionLocal

DEFAULTS = {
    # action: (per client per day, per IP per day)
    "answer": (40, 120),     # chat (RAG or agent), MCP ask / verify_answer
    "upload": (10, 30),
    "voice": (60, 200),      # spoken questions transcribed (T1/T2); each also counts as an answer
}


def _limit(action: str, scope: str) -> int:
    per_client, per_ip = DEFAULTS[action]
    env = os.getenv(f"LIMIT_{action.upper()}_PER_{scope.upper()}")
    return int(env) if env else (per_client if scope == "client" else per_ip)


def enabled() -> bool:
    return os.getenv("LIMITS_ENABLED", "1") != "0"


def _today() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


def check_and_count(action: str, client_id: str | None, ip: str | None) -> None:
    """Count one `action` for this client and IP, or raise 429 if either is over today's limit."""
    if not enabled():
        return
    keys = []
    if client_id:
        keys.append((f"{action}:client:{client_id}", _limit(action, "client")))
    if ip:
        keys.append((f"{action}:ip:{ip}", _limit(action, "ip")))
    if not keys:
        return
    day = _today()
    db = SessionLocal()
    try:
        for key, limit in keys:
            row = db.execute(text("SELECT count FROM usage_counters WHERE day=:d AND key=:k"), {"d": day, "k": key}).fetchone()
            if row and row[0] >= limit:
                what = {"answer": "questions", "upload": "uploads", "voice": "voice questions"}[action]
                raise HTTPException(429, (
                    f"Daily demo limit reached ({limit} {what} per day). DocuMind runs on free-tier hosting and "
                    "LLM quotas, so each visitor gets a fair share. The limit resets at 00:00 UTC."
                ))
        for key, _ in keys:
            db.execute(text(
                "INSERT INTO usage_counters (day, key, count) VALUES (:d, :k, 1) "
                "ON CONFLICT(day, key) DO UPDATE SET count = count + 1"
            ), {"d": day, "k": key})
        # Old days are useless; keep the table small.
        db.execute(text("DELETE FROM usage_counters WHERE day < :d"), {"d": day})
        db.commit()
    finally:
        db.close()


def usage(action: str, client_id: str) -> dict:
    """Today's usage for one client, for the UI."""
    db = SessionLocal()
    try:
        row = db.execute(text("SELECT count FROM usage_counters WHERE day=:d AND key=:k"),
                         {"d": _today(), "k": f"{action}:client:{client_id}"}).fetchone()
    finally:
        db.close()
    return {"used": row[0] if row else 0, "limit": _limit(action, "client") if enabled() else None}
