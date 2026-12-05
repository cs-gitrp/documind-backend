"""R5 several processes: shared burst limits and breakers (Redis), job leases (database).

The Redis tests use a real Redis when REDIS_TEST_URL is set (`docker run -p 6390:6379 redis:7-alpine`, then
REDIS_TEST_URL=redis://127.0.0.1:6390/15); otherwise they're skipped. "Another replica" is simulated by
clearing this process's own state: what's left can only come from Redis.
"""

import datetime as dt
import os

import pytest
from fastapi import HTTPException

from services import limits, llm_router, queue, shared
from models.database import SessionLocal

REDIS = os.getenv("REDIS_TEST_URL", "")
needs_redis = pytest.mark.skipif(not REDIS, reason="set REDIS_TEST_URL to a throwaway Redis database")


@pytest.fixture
def redis_on(monkeypatch):
    monkeypatch.setenv("REDIS_URL", REDIS)
    monkeypatch.setattr(shared, "_client", None)
    monkeypatch.setattr(shared, "_down_until", 0.0)
    shared.client().flushdb()
    yield shared.client()
    shared.client().flushdb()
    monkeypatch.setattr(shared, "_client", None)


def _other_replica():
    limits._buckets.clear()
    llm_router._cooldown.clear()
    llm_router._failures.clear()


@needs_redis
def test_burst_limits_are_shared_by_every_replica(redis_on):
    for _ in range(6):                                    # answers: 6 a minute per client
        limits._check_burst("answer", [("client", "c1"), ("ip", "1.2.3.4")])
        _other_replica()                                  # each question lands on a different replica
    with pytest.raises(HTTPException) as e:
        limits._check_burst("answer", [("client", "c1"), ("ip", "1.2.3.4")])
    assert e.value.status_code == 429 and 1 <= int(e.value.headers["Retry-After"]) <= 10
    limits._check_burst("answer", [("client", "c2"), ("ip", "5.6.7.8")])       # someone else is fine


@needs_redis
def test_a_refused_request_takes_no_tokens_from_its_other_buckets(redis_on):
    for i in range(20):                                   # the IP's 20 a minute, spread over 20 clients
        limits._check_burst("answer", [("client", f"c{i}"), ("ip", "9.9.9.9")])
    with pytest.raises(HTTPException):
        limits._check_burst("answer", [("client", "fresh"), ("ip", "9.9.9.9")])
    # "fresh" lost nothing to the refusal: from another IP it still has all 6
    for _ in range(6):
        limits._check_burst("answer", [("client", "fresh"), ("ip", "1.1.1.1")])


def test_without_redis_each_process_still_limits(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")        # nothing listens there
    monkeypatch.setattr(shared, "_client", None)
    monkeypatch.setattr(shared, "_down_until", 0.0)
    limits._buckets.clear()
    for _ in range(6):
        limits._check_burst("answer", [("client", "solo")])
    with pytest.raises(HTTPException):
        limits._check_burst("answer", [("client", "solo")])
    assert shared.status()["redis"] == "down"
    monkeypatch.setattr(shared, "_client", None)


@needs_redis
def test_a_rate_limited_model_is_skipped_by_every_replica(redis_on, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDERS", "fake,groq")
    monkeypatch.setenv("FAKE_LLM", "1")
    monkeypatch.setenv("GROQ_API_KEY", "x")
    cands = llm_router.candidates("answer")
    llm_router._cool(cands[0], 120)
    _other_replica()
    assert llm_router._order(cands)[0] != cands[0]                     # skipped here too
    assert f"{cands[0].provider}:{cands[0].model}" in llm_router.breaker_state()
    llm_router._cooldown[f"{cands[0].provider}:{cands[0].model}"] = 1.0  # this replica saw trouble…
    llm_router._healthy(cands[0])                                       # …then it answered: cleared for all
    _other_replica()
    assert llm_router._order(cands)[0] == cands[0]


# ── Leases ──

def _job(status="running", owner="other-host:1:abc", beat_ago=None, attempts=1, key=None):
    db = SessionLocal()
    try:
        now = dt.datetime.now(dt.timezone.utc)
        j = queue.Job(key=key or os.urandom(6).hex(), kind="ingest", ref=os.urandom(4).hex(), status=status,
                      owner=owner, attempts=attempts,
                      heartbeat_at=None if beat_ago is None else now - dt.timedelta(seconds=beat_ago))
        db.add(j)
        db.commit()
        return j.id
    finally:
        db.close()


def _status(job_id):
    db = SessionLocal()
    try:
        return db.get(queue.Job, job_id).status
    finally:
        db.close()


def test_a_restart_leaves_other_processes_live_jobs_alone():
    live = _job(beat_ago=3)                                  # another replica's worker, beating
    dead = _job(beat_ago=queue.LEASE_S + 5)                  # its process stopped beating
    old = _job(beat_ago=None)                                # claimed by code from before leases
    out = queue.recover()
    assert _status(live) == "running"
    assert _status(dead) == "queued" and _status(old) == "queued"
    assert out["requeued"] >= 2


def test_a_job_that_keeps_dying_fails_after_max_attempts():
    j = _job(beat_ago=queue.LEASE_S + 5, attempts=queue.MAX_ATTEMPTS)
    queue.recover()
    assert _status(j) == "failed"


def test_an_api_only_replica_runs_no_workers(monkeypatch):
    monkeypatch.setattr(queue, "inline", lambda: False)
    monkeypatch.setenv("JOB_WORKERS", "0")
    monkeypatch.setattr(queue, "_threads", [])
    queue.start()
    assert queue._threads == []


def test_claiming_a_job_takes_its_lease(monkeypatch):
    db = SessionLocal()
    try:
        db.query(queue.Job).filter(queue.Job.status == "queued").update({"status": "done"}, synchronize_session=False)
        db.commit()
    finally:
        db.close()
    j = _job(status="queued", owner=None)
    assert queue._claim() == j
    db = SessionLocal()
    try:
        row = db.get(queue.Job, j)
        assert row.status == "running" and row.owner == shared.INSTANCE and row.heartbeat_at is not None
    finally:
        db.close()
