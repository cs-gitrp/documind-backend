"""
Load shedding: a bounded number of answers in progress per process; past that, a fast, polite "busy".

Without a bound, an overloaded process accepts every question and all of them slow down together until
browsers and proxies time out: everyone waits, nobody is answered (seen in the R5 load test before the
connection fix). With one, at most MAX_ANSWERS stream at once; a new question waits up to WAIT_S for a slot
and otherwise gets 503 with Retry-After, which the web app shows as "busy, try again in a few seconds".

  MAX_CONCURRENT_ANSWERS  (32)  answers streaming at once in this process
  ANSWER_SLOT_WAIT_SECONDS (5)  how long a question may wait for a slot before "busy"

A slot is held for the whole streamed answer and released when the stream ends, fails, or the visitor
leaves (Starlette closes the stream). /health reports slots in use.
"""

from __future__ import annotations

import os
import threading
from collections.abc import AsyncIterator, Callable

from fastapi import HTTPException

MAX_ANSWERS = int(os.getenv("MAX_CONCURRENT_ANSWERS", "32"))
WAIT_S = float(os.getenv("ANSWER_SLOT_WAIT_SECONDS", "5"))
RETRY_AFTER_S = 5

_slots = threading.BoundedSemaphore(MAX_ANSWERS)
_lock = threading.Lock()
STATS = {"in_use": 0, "max": MAX_ANSWERS, "turned_away": 0}


def enter() -> Callable[[], None]:
    """Take an answer slot (waiting up to WAIT_S) or raise 503. Returns the release function (safe to call twice)."""
    if not _slots.acquire(timeout=WAIT_S):
        with _lock:
            STATS["turned_away"] += 1
        raise HTTPException(503, f"DocuMind is busy answering other questions. Try again in {RETRY_AFTER_S} s.",
                            headers={"Retry-After": str(RETRY_AFTER_S)})
    with _lock:
        STATS["in_use"] += 1
    done = threading.Event()

    def release() -> None:
        if done.is_set():
            return
        done.set()
        with _lock:
            STATS["in_use"] -= 1
        _slots.release()

    return release


async def release_after(body: AsyncIterator, release: Callable[[], None]) -> AsyncIterator:
    """Wrap a streaming body so the slot is freed when the stream ends, errors, or is closed by a disconnect."""
    try:
        async for chunk in body:
            yield chunk
    finally:
        release()


def status() -> dict:
    with _lock:
        return dict(STATS)
