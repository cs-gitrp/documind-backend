"""
2.1 notebook (PLAN-2.1 D1): pins. An answer or a passage is copied into the owner's notebook, with where it came
from, so it outlives the chat or the document. A pin can belong to a collection's notebook or the general one.

Owner-only like collections: everything is looked up with the caller's id, and another owner's pin, message or
private document is "not found".
"""

from __future__ import annotations

import json

from sqlalchemy.orm import Session

from models.database import ChatSession, Document, Message, Pin, utc_iso
from services import features

features.register("notebook", default=True)

MAX_PINS = 500             # per owner
MAX_TEXT = 12000           # characters kept from an answer or passage
MAX_NOTE = 2000
SOURCES_MAX = 8            # cited passages kept with an answer


class PinError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def to_dict(p: Pin) -> dict:
    return {"id": p.id, "kind": p.kind, "collection_id": p.collection_id, "text": p.text, "question": p.question,
            "sources": json.loads(p.sources) if p.sources else [], "message_id": p.message_id,
            "session_id": p.session_id, "doc_id": p.doc_id, "doc_name": p.doc_name, "chunk_id": p.chunk_id,
            "page": p.page, "note": p.note or "", "created_at": utc_iso(p.created_at), "updated_at": utc_iso(p.updated_at)}


def _collection(db: Session, owner: str, collection_id: str | None) -> str | None:
    if not collection_id:
        return None
    from services import access

    if access.find(db, collection_id, owner)[0] is None:       # 2.3: a member keeps their own (private) pins here too
        raise PinError(404, "Collection not found")
    return collection_id


def _room(db: Session, owner: str) -> None:
    if db.query(Pin).filter(Pin.client_id == owner).count() >= MAX_PINS:
        raise PinError(409, f"Your notebook is full ({MAX_PINS} pins). Unpin some to add more.")


def pin_answer(db: Session, owner: str, message_id: str, collection_id: str | None, note: str = "") -> Pin:
    msg = db.query(Message).filter(Message.id == message_id, Message.role == "assistant").first()
    session = db.query(ChatSession).filter(ChatSession.id == msg.session_id).first() if msg else None
    if msg is None or session is None or session.client_id != owner:
        raise PinError(404, "Answer not found")
    existing = db.query(Pin).filter(Pin.client_id == owner, Pin.message_id == message_id, Pin.collection_id == collection_id).first()
    if existing:
        return existing
    _room(db, owner)
    question = (db.query(Message).filter(Message.session_id == msg.session_id, Message.role == "user",
                                         Message.created_at <= msg.created_at)
                .order_by(Message.created_at.desc()).first())
    try:
        raw = json.loads(msg.sources or "[]")
    except ValueError:
        raw = []
    sources = []
    for s in raw if isinstance(raw, list) else []:
        if isinstance(s, dict) and s.get("doc_id"):
            sources.append({"doc_id": s.get("doc_id"), "doc_name": s.get("filename") or "", "page": s.get("page"),
                            "chunk_id": s.get("chunk_id"), "text": " ".join(str(s.get("text") or "").split())[:400]})
    pin = Pin(client_id=owner, collection_id=_collection(db, owner, collection_id), kind="answer",
              text=(msg.content or "")[:MAX_TEXT], question=(question.content[:1000] if question else None),
              sources=json.dumps(sources[:SOURCES_MAX]), message_id=msg.id, session_id=msg.session_id,
              note=note[:MAX_NOTE] or None)
    db.add(pin)
    return pin


def pin_passage(db: Session, owner: str, doc_id: str, chunk_id: int, collection_id: str | None, note: str = "") -> Pin:
    from services import sources
    from services.access import readable_by

    doc = db.query(Document).filter(Document.id == doc_id, readable_by(owner)).first()
    if doc is None:
        raise PinError(404, "Document not found")
    existing = db.query(Pin).filter(Pin.client_id == owner, Pin.doc_id == doc_id, Pin.chunk_id == chunk_id,
                                    Pin.kind == "passage", Pin.collection_id == collection_id).first()
    if existing:
        return existing
    try:
        c = sources.chunk(doc_id, chunk_id)
    except (IndexError, FileNotFoundError) as e:
        raise PinError(404, "Passage not found") from e
    _room(db, owner)
    pin = Pin(client_id=owner, collection_id=_collection(db, owner, collection_id), kind="passage",
              text=c["text"][:MAX_TEXT], doc_id=doc_id, doc_name=doc.filename, chunk_id=chunk_id, page=c["page"],
              note=note[:MAX_NOTE] or None)
    db.add(pin)
    return pin


def owned(db: Session, owner: str | None, pin_id: str) -> Pin:
    pin = db.query(Pin).filter(Pin.id == pin_id, Pin.client_id == owner).first() if owner else None
    if pin is None:
        raise PinError(404, "Pin not found")
    return pin


def listing(db: Session, owner: str, collection_id: str | None = None, everything: bool = True) -> list[Pin]:
    q = db.query(Pin).filter(Pin.client_id == owner)
    if collection_id:
        q = q.filter(Pin.collection_id == collection_id)
    elif not everything:
        q = q.filter(Pin.collection_id.is_(None))
    return q.order_by(Pin.created_at.desc()).all()


def forget_collection(db: Session, collection_id: str) -> None:
    """A deleted collection's pins stay, in the general notebook."""
    db.query(Pin).filter(Pin.collection_id == collection_id).update({"collection_id": None}, synchronize_session=False)
