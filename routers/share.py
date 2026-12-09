"""
D3 export and share links (PRD §5.4, TRD §6 D3).

GET    /api/export/{session_id}.md      Markdown download of an owned conversation
POST   /api/share                       {session_id} -> the conversation's link (created once, reused)
GET    /api/share?session_id=…          the existing link, or null
DELETE /api/share/{share_id}            revoke (the link 404s immediately)
GET    /api/share/{share_id}            public, read-only: no client id needed, the id is the secret
"""

from __future__ import annotations

import re
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from models.database import ChatSession, ShareLink, get_db
from services import export, features

router = APIRouter(tags=["share"])
features.register("share", default=True)


def _owned(db: Session, session_id: str, client_id: str | None) -> ChatSession:
    s = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if s is None or not client_id or s.client_id != client_id:
        raise HTTPException(404, "Conversation not found")
    return s


def _link(row: ShareLink | None) -> dict | None:
    return {"id": row.id, "path": f"/share/{row.id}", "created_at": row.created_at.isoformat() + "Z" if row.created_at else None} if row else None


@router.get("/api/export/{session_id}.md", response_class=PlainTextResponse)
def export_markdown(session_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    session = _owned(db, session_id, x_client_id)
    md = export.to_markdown(export.conversation(db, session))
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", session.title or "conversation").strip("-")[:60] or "conversation"
    return PlainTextResponse(md, media_type="text/markdown; charset=utf-8",
                             headers={"Content-Disposition": f'attachment; filename="{name}.md"'})


class ShareIn(BaseModel):
    session_id: str


@router.post("/api/share")
def create_share(body: ShareIn, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    if not features.enabled("share"):
        raise HTTPException(404, "Sharing is turned off")
    session = _owned(db, body.session_id, x_client_id)
    row = db.query(ShareLink).filter(ShareLink.session_id == session.id).first()
    if row is None:
        row = ShareLink(id=secrets.token_urlsafe(16), session_id=session.id, client_id=x_client_id)   # 128 bits
        db.add(row)
        db.commit()
    return _link(row)


@router.get("/api/share")
def find_share(session_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _owned(db, session_id, x_client_id)
    return _link(db.query(ShareLink).filter(ShareLink.session_id == session_id).first())


@router.delete("/api/share/{share_id}")
def revoke_share(share_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    row = db.query(ShareLink).filter(ShareLink.id == share_id).first()
    if row is None or row.client_id != x_client_id:
        raise HTTPException(404, "Link not found")
    db.delete(row)
    db.commit()
    return {"success": True}


@router.get("/api/share/{share_id}")
def view_share(share_id: str, db: Session = Depends(get_db)):
    row = db.query(ShareLink).filter(ShareLink.id == share_id).first()
    session = db.query(ChatSession).filter(ChatSession.id == row.session_id).first() if row else None
    if session is None:
        raise HTTPException(404, "This link was turned off or never existed")
    return export.conversation(db, session)
