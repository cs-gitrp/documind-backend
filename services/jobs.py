"""
A small in-process job runner for slow, per-document work (briefs, maps, audio …).

No queue service: a bounded thread pool, job state in the DocArtifact row, and progress
events kept in memory for the SSE endpoint. A restart loses running jobs; startup marks
them failed (persistence.recover_interrupted) and the user can ask again. That trade-off
fits a single free Space; the TRD lists a real queue as unnecessary at this scale.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from models.database import DocArtifact, SessionLocal

logger = logging.getLogger(__name__)

_pool = ThreadPoolExecutor(max_workers=int(os.getenv("JOB_WORKERS", "2")), thread_name_prefix="artifact-job")
_events: dict[str, list[dict]] = {}
_lock = threading.Lock()
MAX_EVENTS = 200


@dataclass
class BuildOutput:
    payload: dict
    models: list[str] = field(default_factory=list)
    file_path: str | None = None


Report = Callable[..., None]
Builder = Callable[[Report], BuildOutput]


def events(artifact_id: str, since: int = 0) -> list[dict]:
    with _lock:
        return list(_events.get(artifact_id, [])[since:])


def _push(artifact_id: str, event: dict) -> None:
    with _lock:
        lst = _events.setdefault(artifact_id, [])
        lst.append({"t": round(time.time(), 2), **event})
        del lst[:-MAX_EVENTS]


def _set(artifact_id: str, **fields) -> None:
    db = SessionLocal()
    try:
        row = db.query(DocArtifact).filter(DocArtifact.id == artifact_id).first()
        if row:
            for k, v in fields.items():
                setattr(row, k, v)
            db.commit()
    finally:
        db.close()


def run(artifact_id: str, build: Builder) -> None:
    """Run one job synchronously (the pool calls this; tests call it directly)."""

    def report(message: str, pct: float | None = None) -> None:
        _push(artifact_id, {"type": "progress", "message": message, **({"pct": round(pct)} if pct is not None else {})})

    _set(artifact_id, status="running")
    _push(artifact_id, {"type": "status", "status": "running"})
    t0 = time.perf_counter()
    try:
        out = build(report)
        _set(artifact_id, status="ready", payload=json.dumps(out.payload, ensure_ascii=False),
             models=json.dumps(out.models), file_path=out.file_path, error=None)
        _push(artifact_id, {"type": "status", "status": "ready", "ms": round((time.perf_counter() - t0) * 1000)})
    except Exception as e:  # noqa: BLE001 — a failed job must be recorded, never crash the worker
        logger.exception("artifact job %s failed", artifact_id)
        message = str(e) if isinstance(e, UserFacingError) else f"{type(e).__name__}: generation failed"
        _set(artifact_id, status="failed", error=message[:500])
        _push(artifact_id, {"type": "status", "status": "failed", "error": message[:500]})


def submit(artifact_id: str, build: Builder) -> None:
    _push(artifact_id, {"type": "status", "status": "queued"})
    _pool.submit(run, artifact_id, build)


class UserFacingError(Exception):
    """A failure whose message is safe and useful to show (e.g. 'daily free capacity used up')."""
