"""
Artifacts API: request, fetch and follow generated views of a document (TRD §5.1, §8).

POST /api/documents/{doc_id}/artifacts/{kind}   create or return the cached one (202 while working)
GET  /api/documents/{doc_id}/artifacts/{kind}   the latest one for these params, or null
GET  /api/artifacts/{artifact_id}               status + payload
GET  /api/artifacts/{artifact_id}/events        progress as Server-Sent Events until ready/failed
GET  /api/artifacts/{artifact_id}/file          binary output (audio, images)
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from sqlalchemy.orm import Session

from models.database import DocArtifact, Document, SessionLocal, get_db
from services import (  # noqa: F401  (brief, concept_map, entities, study: register their artifact kinds at startup)
    artifacts,
    brief,
    concept_map,
    entities,
    jobs,
    study,
)
from services.demo import visible_to

router = APIRouter(tags=["artifacts"])


def _doc(db: Session, doc_id: str, client_id: str | None) -> Document:
    doc = db.query(Document).filter(Document.id == doc_id, visible_to(client_id)).first()
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


def _artifact(db: Session, artifact_id: str, client_id: str | None) -> DocArtifact:
    row = db.query(DocArtifact).filter(DocArtifact.id == artifact_id).first()
    if not row:
        raise HTTPException(404, "Artifact not found")
    _doc(db, row.doc_id, client_id)          # same visibility as its document
    return row


@router.post("/api/documents/{doc_id}/artifacts/{kind}")
def create_artifact(doc_id: str, kind: str, params: dict | None = Body(None), force: bool = False,
                    x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    doc = _doc(db, doc_id, x_client_id)
    try:
        row = artifacts.request(db, doc, kind, params or {}, client_id=x_client_id, force=force)
    except artifacts.ArtifactError as e:
        raise HTTPException(e.status, str(e)) from e
    return JSONResponse(artifacts.to_dict(row), status_code=200 if row.status == "ready" else 202)


@router.get("/api/documents/{doc_id}/artifacts/{kind}")
def latest_artifact(doc_id: str, kind: str, request: Request, x_client_id: str | None = Header(None),
                    db: Session = Depends(get_db)):
    _doc(db, doc_id, x_client_id)
    params = {k: v for k, v in request.query_params.items()}
    try:
        row = artifacts.find(db, doc_id, kind, params)
    except artifacts.ArtifactError as e:
        raise HTTPException(e.status, str(e)) from e
    # Not generated yet is a normal state, not an error (a 404 here showed as a console error on every first open).
    return artifacts.to_dict(row) if row else None


@router.get("/api/artifacts/{artifact_id}")
def get_artifact(artifact_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    return artifacts.to_dict(_artifact(db, artifact_id, x_client_id))


@router.get("/api/artifacts/{artifact_id}/file")
def artifact_file(artifact_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    row = _artifact(db, artifact_id, x_client_id)
    if not row.file_path or not Path(row.file_path).exists():
        raise HTTPException(404, "No file for this artifact")
    return FileResponse(row.file_path)


@router.get("/api/artifacts/{artifact_id}/events")
async def artifact_events(artifact_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _artifact(db, artifact_id, x_client_id)

    async def stream():
        seen, waited = 0, 0.0
        while waited < 600:
            for ev in jobs.events(artifact_id, seen):
                seen += 1
                yield f"data: {json.dumps(ev)}\n\n"
            s = SessionLocal()
            try:
                status = s.query(DocArtifact.status).filter(DocArtifact.id == artifact_id).scalar()
            finally:
                s.close()
            if status in ("ready", "failed"):
                for ev in jobs.events(artifact_id, seen):
                    yield f"data: {json.dumps(ev)}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'status': status})}\n\n"
                return
            await asyncio.sleep(0.5)
            waited += 0.5
        yield f"data: {json.dumps({'type': 'timeout'})}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
