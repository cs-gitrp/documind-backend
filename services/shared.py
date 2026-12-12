"""
State that must be the same on every server when DocuMind runs as several processes (R5, docs/product/TRD.md).

One process (the Hugging Face Space) keeps it in memory, as before. With REDIS_URL set (the scaled profile,
deploy/scale/), it lives in Redis instead:

* burst limits: one token bucket per client / IP across all API replicas, taken atomically (a Lua script),
  so a script can't get N times the limit by landing on N replicas;
* circuit breakers: a model the provider rate-limited, or a web provider that's down, is skipped by every
  replica, not just the one that found out.

Redis is a helper, never a dependency: if it is down, each process falls back to its own memory and says so
in /health. Limits then hold per replica (still bounded); nothing fails.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid

logger = logging.getLogger(__name__)

# Which process this is, for job leases and /health ("which replica answered").
INSTANCE = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"

_client = None
_client_lock = threading.Lock()
_down_until = 0.0                      # after a Redis error, don't retry it on every request
RETRY_S = 10.0
STATUS = {"redis": "off", "last_error": None}


def redis_url() -> str:
    return os.getenv("REDIS_URL", "").strip()


def client():
    """The Redis client, or None (not configured, or failing: retried every RETRY_S seconds)."""
    global _client, _down_until
    if not redis_url() or time.monotonic() < _down_until:
        return None
    with _client_lock:
        if _client is None:
            import redis

            _client = redis.Redis.from_url(redis_url(), socket_timeout=0.5, socket_connect_timeout=0.5,
                                           decode_responses=True)
        return _client


def failed(e: Exception) -> None:
    """Note a Redis error: fall back to local state for a while."""
    global _down_until
    _down_until = time.monotonic() + RETRY_S
    STATUS.update(redis="down", last_error=f"{type(e).__name__}: {str(e)[:160]}")
    logger.warning("redis unavailable (%s); using this process's own state for %ss", e, RETRY_S)


def ok() -> None:
    if STATUS["redis"] != "up":
        STATUS.update(redis="up", last_error=None)


def status() -> dict:
    if not redis_url():
        return {"redis": "off", "instance": INSTANCE}
    return {**STATUS, "instance": INSTANCE}


# ── Token buckets (burst limits) ──
#
# Each bucket: a hash {tokens, at} in Redis time (milliseconds, from TIME, so replicas' clocks don't matter).
# All buckets of one request are checked and taken together: if any is empty nothing is taken and the
# longest wait comes back.
_TAKE = """
local now_t = redis.call('TIME')
local now = tonumber(now_t[1]) * 1000 + math.floor(tonumber(now_t[2]) / 1000)
local n = #KEYS
local state = {}
local wait = 0
for i = 1, n do
  local rate = tonumber(ARGV[i])
  local per_ms = rate / 60000.0
  local v = redis.call('HMGET', KEYS[i], 'tokens', 'at')
  local tokens = tonumber(v[1]) or rate
  local at = tonumber(v[2]) or now
  tokens = math.min(rate, tokens + (now - at) * per_ms)
  state[i] = tokens
  if tokens < 1 then
    local w = (1 - tokens) / per_ms
    if w > wait then wait = w end
  end
end
if wait > 0 then
  return tostring(wait / 1000.0)
end
for i = 1, n do
  redis.call('HSET', KEYS[i], 'tokens', state[i] - 1, 'at', now)
  redis.call('PEXPIRE', KEYS[i], 120000)
end
return '0'
"""


def take_tokens(buckets: list[tuple[str, int]]) -> float | None:
    """Take one token from each (key, rate-per-minute) bucket in Redis. Returns 0.0 when taken, the wait in
    seconds when refused, or None when Redis isn't available (the caller uses its own buckets)."""
    r = client()
    if r is None:
        return None
    try:
        wait = float(r.eval(_TAKE, len(buckets), *[f"burst:{k}" for k, _ in buckets], *[rate for _, rate in buckets]))
        ok()
        return wait
    except Exception as e:  # noqa: BLE001 — any Redis failure means: decide locally
        failed(e)
        return None


# ── Cool-downs (circuit breakers) ──

def cool(name: str, seconds: float) -> None:
    r = client()
    if r is None:
        return
    try:
        r.set(f"cool:{name}", "1", px=max(1, int(seconds * 1000)))
        ok()
    except Exception as e:  # noqa: BLE001
        failed(e)


def clear(name: str) -> None:
    r = client()
    if r is None:
        return
    try:
        r.delete(f"cool:{name}", f"fail:{name}")
        ok()
    except Exception as e:  # noqa: BLE001
        failed(e)


def cooling(names: list[str]) -> dict[str, float] | None:
    """Seconds left for each name still cooling down (others absent), or None without Redis."""
    r = client()
    if r is None or not names:
        return None
    try:
        p = r.pipeline(transaction=False)
        for n in names:
            p.pttl(f"cool:{n}")
        ttls = p.execute()
        ok()
        return {n: t / 1000.0 for n, t in zip(names, ttls) if t and t > 0}
    except Exception as e:  # noqa: BLE001
        failed(e)
        return None


def count_failure(name: str, window_s: float = 120.0) -> int | None:
    """Consecutive failures of `name` across replicas (reset by clear()), or None without Redis."""
    r = client()
    if r is None:
        return None
    try:
        p = r.pipeline()
        p.incr(f"fail:{name}")
        p.expire(f"fail:{name}", int(window_s))
        n = p.execute()[0]
        ok()
        return int(n)
    except Exception as e:  # noqa: BLE001
        failed(e)
        return None
