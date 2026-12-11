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
import sys
import threading
import time
from pathlib import Path

CACHE = Path(__file__).resolve().parent / "benchmark" / ".cache" / "patient-calls.json"
MAX_WAIT = 900
JUDGE = "openai/gpt-oss-120b"


def install(roles: tuple[str, ...] = ("judge",)) -> None:
    from services import llm_router

    if getattr(llm_router.complete, "_patient", False):
        return
    original = llm_router.complete
    from evals import allowance

    unlimited = llm_router.candidates
    allowance.install()
    every_candidate, pin = llm_router.candidates, threading.local()

    def candidates(role):
        if getattr(pin, "on", False):
            judge = [c for c in unlimited(role) if c.model == JUDGE]
            wait = max((allowance.wait_s(c.provider, c.model) for c in judge), default=0)
            if wait:
                raise llm_router.AllProvidersFailed("evals have used their share of the judge", wait)
            return judge
        return every_candidate(role)
    llm_router.candidates = candidates
    lock = threading.Lock()
    gemini_pause: dict[str, float] = {}
    data: dict = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}

    def complete(role, messages, **kw):
        if role not in roles:
            return original(role, messages, **kw)
        key = hashlib.sha256(json.dumps([role, messages, kw], sort_keys=True, default=str).encode()).hexdigest()
        # An eval's own scoring call (not the app's) is always answered by one model, so scores stay comparable.
        judging = role == "judge" and not sys._getframe(1).f_globals.get("__name__", "").startswith("services.")
        if key in data and data[key]["text"].strip() and not (judging and not str(data[key].get("model")).endswith(JUDGE)):
            provider, _, model = (data[key].get("model") or "cache:saved").partition(":")
            return data[key]["text"], llm_router.Candidate(provider, model)     # callers record which model served
        wait = 60
        while True:
            try:
                pin.on = judging
                text, used = original(role, messages, **kw)
                if judging and not text.strip():        # it spent the whole reply thinking: an item without a verdict
                    pin.on = judging
                    text, used = original(role, messages, **{**kw, "max_tokens": 2 * kw.get("max_tokens", 2000)})
                break
            except llm_router.AllProvidersFailed as e:
                # a per-minute limit clears in seconds and says so; only a wait without a hint, or a long one, grows
                hint = e.retry_after_s
                pause = min(hint + 1, MAX_WAIT) if hint is not None else wait
                if not judging and any(c.provider == "gemini" for c in unlimited(role)):
                    # Gemini's refusals carry no hint (a per-minute limit, or its daily 500, past which some calls still
                    # get through); the hint is Groq's, about its own daily limit. Ask again sooner than that.
                    pause, hint = min(pause, gemini_pause.get(key, 35)), hint if hint is not None else 0.0
                    gemini_pause[key] = min(gemini_pause.get(key, 35) * 1.3, 300)      # it may really be out for the day
                print(f"  {role} unavailable ({str(e)[:120]}); waiting {pause:.0f} s", flush=True)
                time.sleep(pause)
                if hint is None:
                    wait = min(wait * 2, MAX_WAIT)
            finally:
                pin.on = False
        with lock:
            data[key] = {"text": text, "model": f"{used.provider}:{used.model}" if used else None}
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            tmp = CACHE.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(CACHE)                               # never a half-written cache after a kill
        return text, used

    complete._patient = True
    llm_router.complete = complete
