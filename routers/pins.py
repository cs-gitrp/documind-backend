"""
2.1 notebook API (PLAN-2.1 D1, D3).

GET    /api/pins?collection_id=&scope=all|general   the caller's pins, newest first
POST   /api/pins                                    {"kind": "answer", "message_id"} or {"kind": "passage", "doc_id", "chunk_id"}
                                                    (+ "collection_id", "note"); pinning the same thing twice returns the pin
PATCH  /api/pins/{id}                               {"note"} and/or {"collection_id": id | null}
DELETE /api/pins/{id}
POST   /api/pins/report                             {"pin_ids": [...], "title"?}: a report written only from those pins
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models.database import get_db
from services import features
from services import pins as P

router = APIRouter(prefix="/api/pins", tags=["notebook"])


class PinIn(BaseModel):
    kind: Literal["answer", "passage"]
    message_id: str | None = None
    doc_id: str | None = None
    chunk_id: int | None = None
    collection_id: str | None = None
    note: str = Field("", max_length=P.MAX_NOTE)


class PinPatch(BaseModel):
    note: str | None = Field(None, max_length=P.MAX_NOTE)
    collection_id: str | None = None
    move: bool = False          # true: set collection_id (null = the general notebook)


class ReportIn(BaseModel):
    pin_ids: list[str] = Field(min_length=1, max_length=60)
    title: str = Field("", max_length=120)


def _on() -> None:
    if not features.enabled("notebook"):
        raise HTTPException(404, "Not found")


def _owner(x_client_id: str | None) -> str:
    if not x_client_id:
        raise HTTPException(404, "Not found")
    return x_client_id


@router.get("")
def list_pins(collection_id: str | None = None, scope: Literal["all", "general"] = "all",
              x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    if not x_client_id:
        return []
    return [P.to_dict(p) for p in P.listing(db, x_client_id, collection_id, everything=scope == "all")]


@router.post("")
def create_pin(body: PinIn, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    owner = _owner(x_client_id)
    try:
        if body.kind == "answer":
            if not body.message_id:
                raise HTTPException(400, "Say which answer to pin: message_id")
            pin = P.pin_answer(db, owner, body.message_id, body.collection_id, body.note.strip())
        else:
            if not body.doc_id or body.chunk_id is None:
                raise HTTPException(400, "Say which passage to pin: doc_id and chunk_id")
            pin = P.pin_passage(db, owner, body.doc_id, body.chunk_id, body.collection_id, body.note.strip())
    except P.PinError as e:
        raise HTTPException(e.status, str(e)) from e
    db.commit()
    db.refresh(pin)
    return P.to_dict(pin)


@router.patch("/{pin_id}")
def update_pin(pin_id: str, body: PinPatch, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    try:
        pin = P.owned(db, x_client_id, pin_id)
        if body.note is not None:
            pin.note = body.note.strip() or None
        if body.move:
            pin.collection_id = P._collection(db, pin.client_id, body.collection_id)
    except P.PinError as e:
        raise HTTPException(e.status, str(e)) from e
    db.commit()
    db.refresh(pin)
    return P.to_dict(pin)


@router.delete("/{pin_id}")
def delete_pin(pin_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    try:
        db.delete(P.owned(db, x_client_id, pin_id))
    except P.PinError as e:
        raise HTTPException(e.status, str(e)) from e
    db.commit()
    return {"success": True}


@router.post("/report")
def write_report(body: ReportIn, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    from services import notebook_report

    owner = _owner(x_client_id)
    try:
        chosen = [P.owned(db, owner, i) for i in dict.fromkeys(body.pin_ids)]
    except P.PinError as e:
        raise HTTPException(e.status, str(e)) from e
    try:
        return notebook_report.write(chosen, body.title.strip())
    except notebook_report.ReportError as e:
        raise HTTPException(e.status, str(e)) from e
