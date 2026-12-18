"""
2.1 version compare API (PLAN-2.1 C1). The comparison itself is the "changes" artifact on the newer version:
POST /api/documents/{new_id}/artifacts/changes {"against": older_id} (routers/artifacts.py).

GET  /api/documents/{doc_id}/versions   the document's version chain, oldest first
PUT  /api/documents/{doc_id}/previous   {"previous_id": id | null}: say which document this one replaces

Only the owner's own documents can be linked (the shared samples can't), so a chain never crosses owners.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from models.database import Document, get_db
from services import (  # noqa: F401  (doc_compare: the "compare" artifact kind, 2.1 B)
    doc_compare,
    features,
)
from services import versions as V
from services.access import can_read, readable_by

router = APIRouter(prefix="/api/documents", tags=["versions"])


class PreviousIn(BaseModel):
    previous_id: str | None = None


def _on() -> None:
    if not features.enabled("versions"):
        raise HTTPException(404, "Not found")


@router.get("/{doc_id}/versions")
def get_versions(doc_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    doc = db.query(Document).filter(Document.id == doc_id, readable_by(x_client_id)).first()
    if not doc:
        raise HTTPException(404, "Document not found")
    # 2.3: a teammate sees only the versions that are in the collection too, not the names of the rest
    return {"versions": [V.to_dict(d) for d in V.chain(db, doc) if d.client_id == x_client_id or can_read(db, d.id, x_client_id)]}


@router.put("/{doc_id}/previous")
def set_previous(doc_id: str, body: PreviousIn, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    if not x_client_id:
        raise HTTPException(404, "Document not found")
    doc = db.query(Document).filter(Document.id == doc_id, Document.client_id == x_client_id).first()
    if not doc:
        raise HTTPException(404, "Document not found")
    previous = None
    if body.previous_id:
        previous = db.query(Document).filter(Document.id == body.previous_id, Document.client_id == x_client_id).first()
        if not previous:
            raise HTTPException(404, "The earlier version wasn't found among your documents")
    try:
        V.link(db, doc, previous)
    except V.VersionError as e:
        raise HTTPException(e.status, str(e)) from e
    db.commit()
    return {"versions": [V.to_dict(d) for d in V.chain(db, doc)]}
