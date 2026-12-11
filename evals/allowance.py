"""
Leave part of every free model's limit unused by evals (RESERVE), so the app can still be tested and fixed while the
eval queue runs. Installed with evals/patient.py; what's been used is remembered in evals/benchmark/.cache/allowance.json.

Groq doesn't say how much of a model's day is used until it refuses. Its limit empties at a steady rate (limit / 24 h),
so the count here is: the figure in its last refusal, plus what evals used since, minus what has drained since.
Gemini counts requests and starts over at midnight Pacific time. Use by anyone else shows up only in a refusal, which is
the point: the evals' own share is capped, the rest is there for others.
"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

FILE = Path(__file__).resolve().parent / "benchmark" / ".cache" / "allowance.json"
RESERVE = 0.10
GROQ_TOKENS, GEMINI_REQUESTS, DAY = 200_000, 500, 86_400
_lock = threading.Lock()
_REFUSAL = re.compile(r"tokens per day.*?Limit (\d+), Used (\d+)", re.S | re.I)


def _load() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}


def _pacific_day() -> str:
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d")


def _used(row: dict, provider: str) -> float:
    if provider == "gemini":
        return row.get("used", 0) if row.get("day") == _pacific_day() else 0
    return max(0.0, row.get("used", 0) - (time.time() - row.get("at", 0)) * GROQ_TOKENS / DAY)


def _note(provider: str, model: str, *, add: float = 0, exactly: float | None = None) -> None:
    with _lock:
        data = _load()
        key = f"{provider}:{model}"
        used = (_used(data.get(key, {}), provider) if exactly is None else exactly) + add
        data[key] = {"used": round(used), "at": time.time(), "day": _pacific_day()}
        FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(FILE)


def wait_s(provider: str, model: str) -> float:
    """Seconds until evals may use this model again (0: now)."""
    if provider not in ("groq", "gemini"):
        return 0
    used = _used(_load().get(f"{provider}:{model}", {}), provider)
    if provider == "gemini":
        now = datetime.now(ZoneInfo("America/Los_Angeles"))
        return 0 if used < GEMINI_REQUESTS * (1 - RESERVE) else DAY - (now.hour * 3600 + now.minute * 60 + now.second)
    return max(0.0, (used - GROQ_TOKENS * (1 - RESERVE)) * DAY / GROQ_TOKENS)


class _Metered:
    """A client whose chat.completions.create also counts what it used."""

    def __init__(self, client, provider: str) -> None:
        self._client, self._provider = client, provider
        self.chat = self.completions = self

    def create(self, **kw):
        model = kw.get("model", "")
        try:
            resp = self._client.chat.completions.create(**kw)
        except Exception as e:
            m = _REFUSAL.search(str(e))
            if m and self._provider == "groq":
                _note("groq", model, exactly=float(m.group(2)))
            raise
        usage = getattr(resp, "usage", None)        # a stream has none yet: estimate it from the prompt
        tokens = getattr(usage, "total_tokens", None) or len(str(kw.get("messages"))) / 4 + 800
        _note(self._provider, model, add=1 if self._provider == "gemini" else tokens)
        return resp

    def __getattr__(self, name):
        return getattr(self._client, name)


def install() -> None:
    from services import llm_router

    client, candidates = llm_router._client, llm_router.candidates

    def metered(provider, retries):
        return _Metered(client(provider, retries), provider)

    def within(role):
        every = candidates(role)
        waits = {c: wait_s(c.provider, c.model) for c in every}
        free = [c for c in every if not waits[c]]
        if every and not free:
            raise llm_router.AllProvidersFailed(f"evals have used their share of {', '.join(c.model for c in every)}", min(waits.values()))
        return free

    llm_router._client, llm_router.candidates = metered, within
