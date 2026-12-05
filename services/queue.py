"""
R5 Job queue (PRD R5, Phase 7): heavy work (indexing uploads, OCR, generated views) runs through one bounded,
persistent queue instead of a thread per request.

  * Bounded: JOB_WORKERS workers (default 2). Ten scanned uploads at once queue instead of starting ten OCR
    threads that starve chat.
  * Priorities: an upload the user is waiting on (0) before a view they asked for (1) before automatic background
    work like the brief made after indexing (2).
  * Fair: within a priority, the job of the client with the fewest running jobs goes first, then the oldest.
    One person's batch of uploads doesn't block everyone else.
  * Idempotent: a job has a key ("ingest:<doc>", "artifact:<id>"); enqueuing the same work again returns the
    existing job.
  * Survives restarts: jobs live in the database. On startup, jobs that were running are queued again (up to
    MAX_ATTEMPTS); jobs that were waiting simply wait. Before this, a restart marked them all failed.
  * Visible: place in line for the library and generated views (0 running, 1 next, "2 ahead of yours").

Claiming is a conditional UPDATE (status queued -> running), so two workers never take the same job. Storage is
the app's database (SQLite on the Space); the same interface can sit on Redis when several API replicas share
one queue (R5 part 2).

JOBS_INLINE=1 runs a job inside enqueue() (tests, scripts).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable

from sqlalchemy import Column, DateTime, Integer, String, Text, func

from models.database import Base, SessionLocal, engine
from services.shared import INSTANCE

logger = logging.getLogger(__name__)

PRIORITY_UPLOAD, PRIORITY_REQUESTED, PRIORITY_BACKGROUND = 0, 1, 2
MAX_ATTEMPTS = 2
POLL_SECONDS = 2.0
# Leases (R5, several processes): a running job belongs to the process that claimed it, which refreshes its
# heartbeat every HEARTBEAT_S. A job whose heartbeat is older than LEASE_S lost its process and is queued
# again, by whichever process notices first. One process restarting never touches another's live jobs.
HEARTBEAT_S = float(os.getenv("JOB_HEARTBEAT_SECONDS", "5"))
LEASE_S = float(os.getenv("JOB_LEASE_SECONDS", "30"))
SWEEP_S = 10.0


class Job(Base):
    __tablename__ = "jobs"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    key = Column(String, unique=True, nullable=False)          # idempotency key
    kind = Column(String, nullable=False)                      # ingest | artifact
    ref = Column(String, nullable=False)                       # document id or artifact id
    client_id = Column(String)
    priority = Column(Integer, nullable=False, default=PRIORITY_REQUESTED)
    payload = Column(Text)                                     # JSON the handler needs to (re)start the job
    status = Column(String, nullable=False, default="queued")  # queued | running | done | failed
    attempts = Column(Integer, nullable=False, default=0)
    error = Column(Text)
    created_at = Column(DateTime, default=lambda: dt.datetime.now(dt.timezone.utc))
    started_at = Column(DateTime)
    finished_at = Column(DateTime)
    owner = Column(String)                                     # the process running it (services/shared.INSTANCE)
    heartbeat_at = Column(DateTime)                            # refreshed while it runs; stale = its process died


Base.metadata.create_all(bind=engine, tables=[Job.__table__])

Handler = Callable[[Job], None]
_handlers: dict[str, Handler] = {}
_wake = threading.Event()
_stop = threading.Event()
_threads: list[threading.Thread] = []
_started = threading.Lock()


def handler(kind: str):
    """Register the function that runs jobs of a kind. It receives the Job row (detached) and must not raise
    for expected failures: it records them on its own document / artifact."""
    def deco(fn: Handler) -> Handler:
        _handlers[kind] = fn
        return fn
    return deco


def inline() -> bool:
    return os.getenv("JOBS_INLINE", "0") == "1"


def enqueue(kind: str, ref: str, *, client_id: str | None = None, priority: int = PRIORITY_REQUESTED,
            payload: dict | None = None, key: str | None = None) -> str:
    """Queue a job (or return the existing one with the same key). Returns the job id."""
    key = key or f"{kind}:{ref}"
    db = SessionLocal()
    try:
        existing = db.query(Job).filter(Job.key == key).first()
        if existing and existing.status in ("queued", "running"):
            return existing.id
        if existing:                                      # finished before: run again under the same key
            db.delete(existing)
            db.flush()
        job = Job(key=key, kind=kind, ref=ref, client_id=client_id, priority=priority,
                  payload=json.dumps(payload or {}))
        db.add(job)
        db.commit()
        job_id = job.id
    finally:
        db.close()
    if inline():
        _run(job_id)
    else:
        _wake.set()
    return job_id


def _workers() -> int:
    started = sum(1 for t in _threads if t.name.startswith("job-worker"))
    return started or int(os.getenv("JOB_WORKERS", "2"))


def _claim() -> str | None:
    """
    The next job by priority, then fairness (fewest running jobs for its client), then age; None if empty.
    Background work never takes the last free worker (with 2+ workers): an upload arriving while briefs are
    being written starts at once instead of waiting behind them.
    """
    db = SessionLocal()
    try:
        running = dict(db.query(Job.client_id, func.count(Job.id)).filter(Job.status == "running")
                       .group_by(Job.client_id).all())
        background_running = db.query(Job).filter(Job.status == "running", Job.priority >= PRIORITY_BACKGROUND).count()
        reserve = _workers() >= 2 and background_running >= _workers() - 1
        queued = db.query(Job).filter(Job.status == "queued").order_by(Job.priority, Job.created_at).limit(200).all()
        for job in sorted(queued, key=lambda j: (j.priority, running.get(j.client_id, 0), j.created_at)):
            if reserve and job.priority >= PRIORITY_BACKGROUND:
                continue
            now = dt.datetime.now(dt.timezone.utc)
            n = (db.query(Job).filter(Job.id == job.id, Job.status == "queued")
                 .update({"status": "running", "started_at": now, "heartbeat_at": now, "owner": INSTANCE,
                          "attempts": Job.attempts + 1}, synchronize_session=False))
            db.commit()
            if n == 1:                                    # another worker didn't take it first
                return job.id
        return None
    finally:
        db.close()


def _finish(job_id: str, status: str, error: str | None = None) -> None:
    db = SessionLocal()
    try:
        db.query(Job).filter(Job.id == job_id).update(
            {"status": status, "error": error, "finished_at": dt.datetime.now(dt.timezone.utc)}, synchronize_session=False)
        db.commit()
    finally:
        db.close()


def _run(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None:
            return
        if job.status == "queued":                         # inline mode: claim it here
            job.status, job.attempts = "running", (job.attempts or 0) + 1
            job.started_at = job.heartbeat_at = dt.datetime.now(dt.timezone.utc)
            job.owner = INSTANCE
            db.commit()
            db.refresh(job)                               # commit expired the attributes; load them before detaching
        db.expunge(job)
    finally:
        db.close()
    fn = _handlers.get(job.kind)
    if fn is None:
        _finish(job_id, "failed", f"no handler for {job.kind}")
        return
    with _running_lock:
        _running.add(job_id)
    try:
        fn(job)
        _finish(job_id, "done")
    except Exception as e:  # noqa: BLE001  (a job must never take a worker down)
        logger.exception("job %s (%s %s) failed", job_id, job.kind, job.ref)
        _finish(job_id, "failed", f"{type(e).__name__}: {e}"[:500])
    finally:
        with _running_lock:
            _running.discard(job_id)


_running: set[str] = set()                 # jobs this process is running (their heartbeats are ours to send)
_running_lock = threading.Lock()
_last_sweep = 0.0


def _heartbeat() -> None:
    """Refresh the leases of this process's running jobs; every SWEEP_S, re-queue jobs whose lease expired."""
    global _last_sweep
    while not _stop.wait(HEARTBEAT_S):
        with _running_lock:
            mine = list(_running)
        if mine:
            db = SessionLocal()
            try:
                db.query(Job).filter(Job.id.in_(mine), Job.status == "running").update(
                    {"heartbeat_at": dt.datetime.now(dt.timezone.utc)}, synchronize_session=False)
                db.commit()
            except Exception as e:  # noqa: BLE001 — a missed beat is fine; the lease is several beats long
                logger.warning("job heartbeat failed: %s", e)
            finally:
                db.close()
        if time.monotonic() - _last_sweep > SWEEP_S:
            _last_sweep = time.monotonic()
            try:
                out = recover()
                if out["requeued"] or out["failed"]:
                    logger.info("job leases expired: %s", out)
                    _wake.set()
            except Exception as e:  # noqa: BLE001
                logger.warning("job lease sweep failed: %s", e)


def _worker() -> None:
    while not _stop.is_set():
        job_id = _claim()
        if job_id is None:
            _wake.wait(POLL_SECONDS)
            _wake.clear()
            continue
        _run(job_id)


def start(workers: int | None = None) -> None:
    """Start the worker threads (once per process)."""
    if inline():
        return
    with _started:
        if _threads:
            return
        _stop.clear()
        n = int(os.getenv("JOB_WORKERS", "2")) if workers is None else workers
        # JOB_WORKERS=0: an API-only replica (deploy/scale/): it queues jobs, a worker process runs them.
        for i in range(n):
            t = threading.Thread(target=_worker, name=f"job-worker-{i}", daemon=True)
            t.start()
            _threads.append(t)
        if n:
            hb = threading.Thread(target=_heartbeat, name="job-heartbeat", daemon=True)
            hb.start()
            _threads.append(hb)
    _wake.set()


def stop(timeout: float = 5.0) -> None:
    """Stop the workers after their current job (shutdown; tests)."""
    _stop.set()
    _wake.set()
    with _started:
        for t in _threads:
            t.join(timeout)
        _threads.clear()


def recover() -> dict:
    """
    Running jobs whose process died: queue them again (they restart from the beginning; handlers are
    idempotent), or fail them after MAX_ATTEMPTS. A job is dead when its lease expired (no heartbeat for
    LEASE_S) or it has no lease (claimed by code older than leases). Live jobs of other processes, and of this
    one, are left alone, so any process may call this at any time: at startup and on every sweep. Returns counts.
    """
    db = SessionLocal()
    try:
        out = {"requeued": 0, "failed": 0, "waiting": db.query(Job).filter(Job.status == "queued").count()}
        cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=LEASE_S)
        dead = (db.query(Job).filter(Job.status == "running")
                .filter((Job.heartbeat_at.is_(None)) | (Job.heartbeat_at < cutoff)))
        for job in dead.all():
            if (job.attempts or 0) >= MAX_ATTEMPTS:
                job.status, job.error = "failed", "interrupted by restarts too many times"
                out["failed"] += 1
            else:
                job.status, job.owner, job.heartbeat_at = "queued", None, None
                out["requeued"] += 1
        db.commit()
        return out
    finally:
        db.close()


def active_refs() -> set[str]:
    """Refs (document / artifact ids) with a queued or running job: their work is still coming."""
    db = SessionLocal()
    try:
        return {r for (r,) in db.query(Job.ref).filter(Job.status.in_(("queued", "running"))).all()}
    finally:
        db.close()


def position(ref: str) -> int | None:
    """
    Place in line: 0 = running now, 1 = next to start, n = n-1 waiting jobs start first. None when it has no job.
    (A waiting job is never 0: the UI would show it as running.)
    """
    db = SessionLocal()
    try:
        job = db.query(Job).filter(Job.ref == ref, Job.status.in_(("queued", "running"))).order_by(Job.created_at.desc()).first()
        if job is None:
            return None
        if job.status == "running":
            return 0
        ahead = db.query(Job).filter(Job.status == "queued").filter(
            (Job.priority < job.priority) | ((Job.priority == job.priority) & (Job.created_at < job.created_at))).count()
        return ahead + 1
    finally:
        db.close()


def stats() -> dict:
    db = SessionLocal()
    try:
        rows = dict(db.query(Job.status, func.count(Job.id)).group_by(Job.status).all())
        return {"workers": len(_threads), "inline": inline(), **{s: rows.get(s, 0) for s in ("queued", "running", "done", "failed")}}
    finally:
        db.close()
