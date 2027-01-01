"""
Artifacts: everything DocuMind generates from one document, cached and shareable
(docs/product/TRD.md §5.1).

A feature registers a builder for its `kind`:

    @register("brief", version="1", feature="brief", est_tokens=6000)
    def build_brief(doc, params, report) -> BuildOutput: ...

`request()` returns the cached artifact when one with the same (kind, params, version)
exists, otherwise queues a job. Bumping `version` (new prompt, new model) regenerates.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from config import ARTIFACT_DIR
from models.database import DocArtifact, Document, utc_iso
from services import features, jobs, quota


@dataclass
class Kind:
    name: str
    version: str
    build: Callable[[Document, dict, jobs.Report], jobs.BuildOutput]
    feature: str | None
    est_tokens: int
    check_params: Callable[[dict], str | None] | None = None    # returns an error message for bad params


KINDS: dict[str, Kind] = {}


class ArtifactError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def register(name: str, version: str, feature: str | None = None, est_tokens: int = 0,
             check_params: Callable[[dict], str | None] | None = None):
    def deco(fn):
        KINDS[name] = Kind(name, version, fn, feature, est_tokens, check_params)
        if feature:
            features.register(feature)
        return fn
    return deco


def params_hash(kind: Kind, params: dict) -> str:
    blob = json.dumps({"kind": kind.name, "version": kind.version, "params": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def file_path(doc_id: str, kind: str, artifact_id: str, ext: str) -> str:
    """Where a builder writes binary output; persistence and deletion find it by the doc_id prefix."""
    Path(ARTIFACT_DIR).mkdir(parents=True, exist_ok=True)
    return str(Path(ARTIFACT_DIR) / f"{doc_id}__{kind}__{artifact_id}.{ext}")


def _kind(name: str) -> Kind:
    kind = KINDS.get(name)
    if not kind or (kind.feature and not features.enabled(kind.feature)) or not features.enabled("artifacts"):
        raise ArtifactError(404, f"Unknown or disabled artifact kind: {name}")
    return kind


def _check(kind: Kind, params: dict) -> None:
    if kind.check_params and (msg := kind.check_params(params)):
        raise ArtifactError(400, msg)


def find(db: Session, doc_id: str, name: str, params: dict | None = None) -> DocArtifact | None:
    kind = _kind(name)
    _check(kind, params or {})
    h = params_hash(kind, params or {})
    return (db.query(DocArtifact)
            .filter(DocArtifact.doc_id == doc_id, DocArtifact.kind == name, DocArtifact.params_hash == h)
            .order_by(DocArtifact.created_at.desc()).first())


def request(db: Session, doc: Document, name: str, params: dict | None = None,
            client_id: str | None = None, force: bool = False) -> DocArtifact:
    """Return the cached artifact, or create one and queue its job."""
    params = params or {}
    kind = _kind(name)
    existing = find(db, doc.id, name, params)
    if existing and not force and existing.status in ("queued", "running", "ready"):
        return existing
    if doc.status != "indexed":
        raise ArtifactError(409, "The document is still being indexed.")
    if kind.est_tokens and not quota.allow_tokens(kind.est_tokens, background=True):
        raise ArtifactError(429, "Today's free AI capacity for generated views is used up. It resets at 00:00 UTC; "
                                 "questions in chat still work.")
    row = DocArtifact(doc_id=doc.id, kind=name, params_hash=params_hash(kind, params),
                      params=json.dumps(params, sort_keys=True), status="queued", client_id=client_id)
    db.add(row)
    db.commit()
    db.refresh(row)
    doc_snapshot = Document(id=doc.id, filename=doc.filename, file_type=doc.file_type,
                            page_count=doc.page_count, chunk_count=doc.chunk_count, status=doc.status)
    jobs.submit(row.id, lambda report: kind.build(doc_snapshot, params, report))
    db.refresh(row)          # the job may already have finished (fast builders, inline runs in tests)
    return row


def _position(artifact_id: str) -> int | None:
    from services import queue

    return queue.position(artifact_id)


def to_dict(row: DocArtifact) -> dict:
    return {
        "id": row.id, "doc_id": row.doc_id, "kind": row.kind, "status": row.status,
        "params": json.loads(row.params or "{}"),
        "payload": json.loads(row.payload) if row.payload else None,
        "has_file": bool(row.file_path), "models": json.loads(row.models or "[]"), "error": row.error,
        # Latest progress line, for clients that poll (browsers' EventSource can't send the client-id header).
        "progress": next((e for e in reversed(jobs.events(row.id)) if e.get("type") == "progress"), None)
        if row.status in ("queued", "running") else None,
        # R5: place in line while it waits (1 = next, n = n-1 start first)
        "queue_position": _position(row.id) if row.status == "queued" else None,
        "created_at": utc_iso(row.created_at),
        "updated_at": utc_iso(row.updated_at),
    }


def delete_for_doc(db: Session, doc_id: str) -> int:
    """Everything made from a document, comparisons stored on another document that quote it included."""
    from services.access import SECOND_DOCUMENT

    quoting = and_(DocArtifact.kind.in_(SECOND_DOCUMENT), DocArtifact.params.contains(doc_id, autoescape=True))
    rows = db.query(DocArtifact).filter(or_(DocArtifact.doc_id == doc_id, quoting)).all()
    for r in rows:
        if r.file_path:
            Path(r.file_path).unlink(missing_ok=True)
        db.delete(r)
    return len(rows)
