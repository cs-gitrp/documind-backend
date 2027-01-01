"""
Generated views (briefs, maps, audio …) as jobs: state in the DocArtifact row, progress events in memory for the
SSE endpoint, execution through the persistent queue (services/queue.py: bounded workers, priorities, per-client
fairness, restarts resume instead of failing).
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from models.database import DocArtifact, SessionLocal

logger = logging.getLogger(__name__)

_builders: dict[str, Callable] = {}           # this process's build closures; after a restart, rebuilt from the row
_background: contextvars.ContextVar[bool] = contextvars.ContextVar("job_background", default=False)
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


def _set(artifact_id: str, **fields) -> bool:
    """False when the artifact is gone (its document was deleted)."""
    db = SessionLocal()
    try:
        row = db.query(DocArtifact).filter(DocArtifact.id == artifact_id).first()
        if row:
            for k, v in fields.items():
                setattr(row, k, v)
            db.commit()
        return row is not None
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
        kept = _set(artifact_id, status="ready", payload=json.dumps(out.payload, ensure_ascii=False),
                    models=json.dumps(out.models), file_path=out.file_path, error=None)
        if not kept and out.file_path:                 # deleted while it was being made
            Path(out.file_path).unlink(missing_ok=True)
        _push(artifact_id, {"type": "status", "status": "ready", "ms": round((time.perf_counter() - t0) * 1000)})
    except Exception as e:  # noqa: BLE001 — a failed job must be recorded, never crash the worker
        logger.exception("artifact job %s failed", artifact_id)
        message = str(e) if isinstance(e, UserFacingError) else f"{type(e).__name__}: generation failed"
        _set(artifact_id, status="failed", error=message[:500])
        _push(artifact_id, {"type": "status", "status": "failed", "error": message[:500]})


@contextmanager
def background() -> Iterator[None]:
    """Jobs submitted inside run at background priority (automatic work nobody is waiting for)."""
    token = _background.set(True)
    try:
        yield
    finally:
        _background.reset(token)


def submit(artifact_id: str, build: Builder) -> None:
    from services import queue

    _push(artifact_id, {"type": "status", "status": "queued"})
    _builders[artifact_id] = build
    db = SessionLocal()
    try:
        row = db.query(DocArtifact).filter(DocArtifact.id == artifact_id).first()
        client_id = row.client_id if row else None
    finally:
        db.close()
    queue.enqueue("artifact", artifact_id, client_id=client_id,
                  priority=queue.PRIORITY_BACKGROUND if _background.get() else queue.PRIORITY_REQUESTED)


def _rebuild(artifact_id: str) -> Builder | None:
    """After a restart the closure is gone: rebuild it from the artifact's kind, params and document."""
    from models.database import Document
    from services import artifacts

    db = SessionLocal()
    try:
        row = db.query(DocArtifact).filter(DocArtifact.id == artifact_id).first()
        doc = db.query(Document).filter(Document.id == row.doc_id).first() if row else None
        if row is None or doc is None or row.kind not in artifacts.KINDS:
            return None
        kind, params = artifacts.KINDS[row.kind], json.loads(row.params or "{}")
        snap = Document(id=doc.id, filename=doc.filename, file_type=doc.file_type, page_count=doc.page_count,
                        chunk_count=doc.chunk_count, status=doc.status)
    finally:
        db.close()
    return lambda report: kind.build(snap, params, report)


def _artifact_job(job) -> None:
    build = _builders.pop(job.ref, None) or _rebuild(job.ref)
    if build is None:
        _set(job.ref, status="failed", error="its document is gone")
        return
    run(job.ref, build)


def _register() -> None:
    from services import queue

    queue.handler("artifact")(_artifact_job)


_register()


class UserFacingError(Exception):
    """A failure whose message is safe and useful to show (e.g. 'daily free capacity used up')."""
