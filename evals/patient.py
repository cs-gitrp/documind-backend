"""
Make an eval's LLM calls patient and resumable, for long runs on free tiers (GitHub Actions, evals.yml).

`install(roles)` wraps services.llm_router.complete for those roles:
  * when every model of the role is rate-limited or down, wait (1, 2, 4 ... 15 min) and try again, instead of
    returning nothing: an eval that records "no verdict" for a missed call looks finished but isn't;
  * every reply is saved to evals/benchmark/.cache/patient-calls.json the moment it arrives, so a run stopped by a
    job time limit or a shutdown continues where it was, without spending the quota twice.

Only evals call this: the app's own calls keep failing fast to their fallbacks.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

CACHE = Path(__file__).resolve().parent / "benchmark" / ".cache" / "patient-calls.json"
MAX_WAIT = 900


def install(roles: tuple[str, ...] = ("judge",)) -> None:
    from services import llm_router

    if getattr(llm_router.complete, "_patient", False):
        return
    original = llm_router.complete
    data: dict = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    def complete(role, messages, **kw):
        if role not in roles:
            return original(role, messages, **kw)
        key = hashlib.sha256(json.dumps([role, messages, kw], sort_keys=True, default=str).encode()).hexdigest()
        if key in data:
            provider, _, model = (data[key].get("model") or "cache:saved").partition(":")
            return data[key]["text"], llm_router.Candidate(provider, model)     # callers record which model served
        wait = 60
        while True:
            try:
                text, used = original(role, messages, **kw)
                break
            except llm_router.AllProvidersFailed as e:
                print(f"  {role} unavailable ({str(e)[:120]}); waiting {wait // 60} min", flush=True)
                time.sleep(wait)
                wait = min(wait * 2, MAX_WAIT)
        data[key] = {"text": text, "model": f"{used.provider}:{used.model}" if used else None}
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CACHE)                                   # never a half-written cache after a kill
        return text, used

    complete._patient = True
    llm_router.complete = complete
