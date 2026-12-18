"""
Fair-use daily limits for the public demo.

Accounts are intentionally out of scope (anonymous per-browser client ids keep the demo
one-click), so abuse protection is a per-client and per-IP daily cap on the actions
that spend free-tier quota: LLM answers and document uploads. Counters live in the
database, so they survive restarts (the database is persisted, see persistence.py).

Limits are generous for a real visitor and configurable via env; LIMITS_ENABLED=0
turns them off (tests, local development).

R5: on top of the daily caps, a per-minute token bucket per client and per IP smooths bursts (a script firing 40
questions in ten seconds would hit the free LLMs' per-minute limits and slow everyone's answers). Buckets are
in memory, per process (one Space process today; a Redis store when replicas share limits). Every 429 carries
Retry-After so the web app can say how long to wait.
"""

from __future__ import annotations

import datetime
import math
import os
import threading
import time

from fastapi import HTTPException
from sqlalchemy import text

from models.database import SessionLocal

DEFAULTS = {
    # action: (per client per day, per IP per day)
    "answer": (40, 120),     # chat (RAG or agent), MCP ask / verify_answer
    "upload": (10, 30),
    "voice": (60, 200),      # spoken questions transcribed (T1/T2); each also counts as an answer
    "register": (20, 20),    # assistants registering with DocuMind's sign-in (per IP; there's no client yet)
    "create": (10, 30),      # Visuals 2 generated pages and pictures (each is a long model call)
}


# action: (per client per minute, per IP per minute). An IP can hold several visitors (a classroom, an office).
BURST = {
    "answer": (6, 20),
    "upload": (5, 15),
    "voice": (10, 30),
    "pair": (5, 5),          # pairing-code claims (D4): guessing is impractical at this rate
    "register": (5, 5),
    "create": (3, 6),
    "invite": (10, 20),      # 2.3 team spaces: making, opening and accepting invite links
    "comment": (20, 60),
}
_WHAT = {"create": "generated pages and pictures", "answer": "questions", "upload": "uploads", "voice": "voice questions", "pair": "pairing attempts", "register": "assistant registrations",
         "invite": "invite links", "comment": "comments"}


class TokenBucket:
    """`rate` tokens a minute, at most `rate` stored: a burst of `rate`, then one per 60/rate seconds."""

    def __init__(self, rate: int, now: float) -> None:
        self.rate, self.tokens, self.at = rate, float(rate), now

    def take(self, now: float) -> float:
        """0 when a token was taken, else the seconds until one is available."""
        self.tokens = min(self.rate, self.tokens + (now - self.at) * self.rate / 60.0)
        self.at = now
        if self.tokens >= 1:
            self.tokens -= 1
            return 0.0
        return (1 - self.tokens) * 60.0 / self.rate


_buckets: dict[str, TokenBucket] = {}
_bucket_lock = threading.Lock()
MAX_BUCKETS = 20000


def _burst(action: str, scope: str) -> int:
    per_client, per_ip = BURST[action]
    env = os.getenv(f"BURST_{action.upper()}_PER_{scope.upper()}")
    return int(env) if env else (per_client if scope == "client" else per_ip)


def _check_burst(action: str, keys: list[tuple[str, str]], now: float | None = None) -> None:
    """Take one token from every bucket (client and IP) or raise 429 with the wait; nothing is taken on refusal.
    With REDIS_URL the buckets are shared by every replica (services/shared.py); without it, or if Redis
    fails, each process keeps its own."""
    from services import shared

    shared_wait = shared.take_tokens([(f"{action}:{scope}:{ident}", _burst(action, scope)) for scope, ident in keys])
    if shared_wait is not None:
        if shared_wait > 0:
            wait = math.ceil(shared_wait)
            raise HTTPException(429, f"Too many {_WHAT[action]} in a minute. Try again in {wait} s.",
                                headers={"Retry-After": str(wait)})
        return
    now = time.monotonic() if now is None else now
    with _bucket_lock:
        if len(_buckets) > MAX_BUCKETS:                     # idle buckets are full anyway: forget them
            for k in [k for k, b in _buckets.items() if now - b.at > 120]:
                del _buckets[k]
        buckets = []
        for scope, ident in keys:
            k = f"{action}:{scope}:{ident}"
            if k not in _buckets:
                _buckets[k] = TokenBucket(_burst(action, scope), now)
            buckets.append(_buckets[k])
        waits = [b.take(now) for b in buckets]
        if any(waits):
            for b, w in zip(buckets, waits, strict=False):   # give back the tokens the others took
                if not w:
                    b.tokens = min(b.rate, b.tokens + 1)
            wait = math.ceil(max(waits))
            raise HTTPException(429, f"Too many {_WHAT[action]} in a minute. Try again in {wait} s.",
                                headers={"Retry-After": str(wait)})


def _seconds_to_midnight_utc() -> int:
    now = datetime.datetime.now(datetime.timezone.utc)
    tomorrow = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((tomorrow - now).total_seconds()))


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
    _check_burst(action, [(k.split(":")[1], k.split(":", 2)[2]) for k, _ in keys])
    day = _today()
    db = SessionLocal()
    try:
        for key, limit in keys:
            row = db.execute(text("SELECT count FROM usage_counters WHERE day=:d AND key=:k"), {"d": day, "k": key}).fetchone()
            if row and row[0] >= limit:
                raise HTTPException(429, (
                    f"Daily demo limit reached ({limit} {_WHAT[action]} per day). DocuMind runs on free-tier hosting "
                    "and LLM quotas, so each visitor gets a fair share. The limit resets at 00:00 UTC."
                ), headers={"Retry-After": str(_seconds_to_midnight_utc())})
        for key, _ in keys:
            db.execute(text(
                "INSERT INTO usage_counters (day, key, count) VALUES (:d, :k, 1) "
                "ON CONFLICT(day, key) DO UPDATE SET count = usage_counters.count + 1"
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
