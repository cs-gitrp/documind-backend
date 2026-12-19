"""
Feature evals for the Benchmarks page: every measure the eval queue has published (REPORT.json on the eval-queue-state
branch), so the page always shows the latest run, never a copy that went stale in the code.

Read from GitHub, kept for CACHE_S; if GitHub can't be reached, the snapshot in evals/feature-evals.json (refreshed when
a release brings new results) is served instead, and says so.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

URL = os.getenv("FEATURE_EVALS_URL",
                "https://raw.githubusercontent.com/cs-gitrp/documind-backend/eval-queue-state/REPORT.json")
SNAPSHOT = Path(__file__).resolve().parents[1] / "evals" / "feature-evals.json"
CACHE_S = 30 * 60
FAILED_RETRY_S = 5 * 60        # after a failed fetch, the snapshot is served this long before GitHub is tried again
TIMEOUT_S = 5

_lock = threading.Lock()
_cache: dict = {"at": 0.0, "ttl": 0.0, "data": None}


def _valid(d: object) -> bool:
    return isinstance(d, dict) and isinstance(d.get("rows"), list) and all(
        isinstance(r, dict) and r.get("feature") and r.get("measure") for r in d["rows"])


def _snapshot() -> dict:
    d = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    return {**d, "source": "snapshot"}


def latest() -> dict:
    """{"judge", "rows": [...], "source": "live" | "snapshot"}; never raises while the snapshot is readable."""
    now = time.monotonic()
    with _lock:
        if _cache["data"] is not None and now - _cache["at"] < _cache["ttl"]:
            return _cache["data"]
    try:
        r = httpx.get(URL, timeout=TIMEOUT_S, follow_redirects=True)
        r.raise_for_status()
        d = r.json()
        if not _valid(d):
            raise ValueError("REPORT.json is not in the expected shape")
        data, ttl = {**d, "source": "live"}, CACHE_S
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("feature evals: serving the snapshot (%s)", e)
        data, ttl = _snapshot(), FAILED_RETRY_S
    with _lock:
        _cache.update(at=now, ttl=ttl, data=data)
    return data


def _clear() -> None:
    """Tests: forget the cached copy."""
    with _lock:
        _cache.update(at=0.0, ttl=0.0, data=None)
