"""
Artifacts API: request, fetch and follow generated views of a document (TRD §5.1, §8).

POST /api/documents/{doc_id}/artifacts/{kind}   create or return the cached one (202 while working)
GET  /api/documents/{doc_id}/artifacts/{kind}   the latest one for these params, or null
GET  /api/artifacts/{artifact_id}               status + payload
GET  /api/artifacts/{artifact_id}/events        progress as Server-Sent Events until ready/failed
GET  /api/artifacts/{artifact_id}/file          binary output (audio, images)
GET  /api/templates                             D2 template catalogue
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from sqlalchemy.orm import Session

from models.database import DocArtifact, Document, SessionLocal, get_db
from services import (  # noqa: F401  (actions, audio_overview, brief, concept_map, consistency, entities, page_maker, study, templates: artifact kinds)
    actions,
    artifacts,
    audio_overview,
    brief,
    concept_map,
    consistency,
    entities,
    features,
    jobs,
    page_maker,
    study,
    templates,
)
from services.access import can_read_artifact, readable_by

router = APIRouter(tags=["artifacts"])


def _doc(db: Session, doc_id: str, client_id: str | None) -> Document:
    doc = db.query(Document).filter(Document.id == doc_id, readable_by(client_id)).first()
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


def _artifact(db: Session, artifact_id: str, client_id: str | None) -> DocArtifact:
    row = db.query(DocArtifact).filter(DocArtifact.id == artifact_id).first()
    if not row:
        raise HTTPException(404, "Artifact not found")
    _doc(db, row.doc_id, client_id)          # same visibility as its document
    _second(db, row.kind, json.loads(row.params) if row.params else {}, client_id)
    return row


def _second(db: Session, kind: str, params: dict | None, client_id: str | None) -> None:
    """2.3: a comparison quotes a second document, so the caller must be able to read that one too."""
    if not can_read_artifact(db, kind, params, client_id):
        raise HTTPException(404, "Document not found")


@router.post("/api/documents/{doc_id}/artifacts/{kind}")
def create_artifact(doc_id: str, kind: str, request: Request, params: dict | None = Body(None), force: bool = False,
                    x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    doc = _doc(db, doc_id, x_client_id)
    _second(db, kind, params, x_client_id)
    if kind in ("page", "illustration"):                # Visuals 2: the same fair share as from the chat
        from services.limits import check_and_count

        check_and_count("create", x_client_id, request.client.host if request.client else None)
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
    _second(db, kind, params, x_client_id)
    try:
        row = artifacts.find(db, doc_id, kind, params)
    except artifacts.ArtifactError as e:
        raise HTTPException(e.status, str(e)) from e
    # Not generated yet is a normal state, not an error (a 404 here showed as a console error on every first open).
    return artifacts.to_dict(row) if row else None


@router.get("/api/templates")
def list_templates():
    """D2: the one-click templates (request one as artifact kind "template" with params {"template": id})."""
    return templates.catalogue() if features.enabled("templates") else []


@router.get("/api/documents/{doc_id}/actions.ics")
def actions_calendar(doc_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """D1: the document's dated actions as an iCalendar file (Google Calendar, Outlook, Apple Calendar)."""
    import config
    from services.brief import load_chunks

    doc = _doc(db, doc_id, x_client_id)
    row = artifacts.find(db, doc_id, "actions")
    if not row or row.status != "ready" or not row.payload:
        raise HTTPException(409, "The actions list isn't ready yet.")
    items = json.loads(row.payload)["items"]
    if not any(it.get("date") for it in items):
        raise HTTPException(404, "No item in this document has an exact date to add to a calendar.")
    passages = {c["chunk_id"]: c["chunk"] for c in load_chunks(doc_id, config.INDEX_DIR)}
    name = doc.filename.rsplit(".", 1)[0]
    safe = re.sub(r"[^\w.-]+", "-", name)[:60] or "document"
    return Response(actions.to_ics(doc.filename, items, passages), media_type="text/calendar; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{safe}-actions.ics"'})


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


# ── Visuals 2 generated pages: a signed link the web app's sandboxed frame can open ──

@router.post("/api/artifacts/{artifact_id}/view")
def page_view_link(artifact_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    row = _artifact(db, artifact_id, x_client_id)
    if row.kind != "page" or row.status != "ready":
        raise HTTPException(409, "This page isn't ready yet.")
    return {"path": f"/api/pages/{artifact_id}?t={page_maker.view_token(artifact_id)}", "expires_in": page_maker.VIEW_TTL}


@router.get("/api/pages/{artifact_id}")
def page_view(artifact_id: str, t: str = "", db: Session = Depends(get_db)):
    from fastapi.responses import HTMLResponse

    from config import WEB_ORIGINS

    if not page_maker.token_ok(artifact_id, t):
        raise HTTPException(403, "This page link has expired. Open the page again from the chat.")
    row = db.query(DocArtifact).filter(DocArtifact.id == artifact_id, DocArtifact.kind == "page").first()
    if not row or row.status != "ready" or not row.payload:
        raise HTTPException(404, "Page not found")
    html = page_maker.with_current_bridge(json.loads(row.payload)["html"])
    return HTMLResponse(html, headers=page_maker.response_headers(list(dict.fromkeys(WEB_ORIGINS))))
