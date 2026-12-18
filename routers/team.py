"""
2.3 team spaces (services/team.py): share a collection, and discuss what's in it.

    POST   /api/collections/invites/preview        {token}         what the link opens (name, role, size; no file names)
    POST   /api/collections/invites/accept         {token, name}
    GET    /api/collections/{id}/team                               members; open invite links for the owner
    PUT    /api/collections/{id}/team/me           {name}           the caller's display name here
    POST   /api/collections/{id}/team/invites      {role}           owner; the token is returned this once
    DELETE /api/collections/{id}/team/invites/{invite_id}           owner
    PATCH  /api/collections/{id}/team/members/{member_id} {role}    owner
    DELETE /api/collections/{id}/team/members/{member_id}           owner, or yourself (leave)
    GET    /api/collections/{id}/comments?doc_id=                   threads (the whole list marks them seen)
    POST   /api/collections/{id}/comments          {body, parent_id?, doc_id?, chunk_id?}
    PATCH  /api/collections/{id}/comments/{cid}    {body?} your own, {resolved?} any member
    DELETE /api/collections/{id}/comments/{cid}                     your own, or the owner

Someone who isn't in the collection gets a 404 everywhere, the same as for a collection that doesn't exist.
Tokens travel in request bodies (never a URL path), so they don't end up in access logs.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from models.database import Collection, get_db
from services import access, features, limits
from services import team as T

router = APIRouter(prefix="/api/collections", tags=["team"])


class TokenIn(BaseModel):
    token: str = Field(min_length=10, max_length=100)


class AcceptIn(TokenIn):
    name: str = Field(default="", max_length=200)


class NameIn(BaseModel):
    name: str = Field(max_length=200)


class RoleIn(BaseModel):
    role: Literal["viewer", "editor"]


class CommentIn(BaseModel):
    body: str = Field(max_length=10000)
    parent_id: str | None = None
    doc_id: str | None = None
    chunk_id: int | None = None


class CommentPatch(BaseModel):
    body: str | None = Field(default=None, max_length=10000)
    resolved: bool | None = None


def _on() -> None:
    if not (features.enabled("collections") and features.enabled("team_spaces")):
        raise HTTPException(404, "Not found")


def _get(db: Session, collection_id: str, me: str | None, owner: bool = False) -> Collection:
    _on()
    row, role = access.find(db, collection_id, me)
    if row is None:
        raise HTTPException(404, "Collection not found")
    if owner and role != "owner":
        raise HTTPException(403, "Only the collection's owner can do that.")
    return row


def _fail(db: Session, e: T.TeamError) -> HTTPException:
    db.rollback()
    return HTTPException(e.status, str(e))


def _burst(action: str, me: str | None, request: Request) -> None:
    if limits.enabled():
        ip = request.client.host if request.client else "unknown"
        limits._check_burst(action, [("client", me or ip), ("ip", ip)])


def _team(db: Session, row: Collection, me: str) -> dict:
    return {"role": access.role(db, row, me), "members": T.members(db, row, me),
            "named": T.member(db, row.id, me) is not None,
            "invites": T.invites(db, row) if row.client_id == me else []}


# ── Invites ──

@router.post("/invites/preview")
def preview_invite(body: TokenIn, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    _burst("invite", x_client_id, request)
    try:
        inv, col = T.open_invite(db, body.token)
    except T.TeamError as e:
        raise _fail(db, e) from e
    from services import collections as C

    people = T.members(db, col, x_client_id or "")
    return {"collection_id": col.id if access.role(db, col, x_client_id) else None, "name": col.name, "role": inv.role,
            "invited_by": people[0]["name"], "members": len(people), "documents": len(C.document_ids(db, col.id))}


@router.post("/invites/accept")
def accept_invite(body: AcceptIn, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    if not x_client_id:
        raise HTTPException(400, "This browser has no DocuMind id yet; reload the app.")
    _burst("invite", x_client_id, request)
    try:
        col = T.accept(db, body.token, x_client_id, body.name)
        collection_id = col.id
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    except IntegrityError as e:                       # a double click: the first one already joined
        db.rollback()
        raise HTTPException(409, "You've already joined. Open Collections to find it.") from e
    return {"collection_id": collection_id}


# ── Members ──

@router.get("/{collection_id}/team")
def get_team(collection_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    return _team(db, _get(db, collection_id, x_client_id), x_client_id)


@router.put("/{collection_id}/team/me")
def set_my_name(collection_id: str, body: NameIn, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id)
    try:
        T.set_name(db, row, x_client_id, body.name)
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    return _team(db, row, x_client_id)


@router.post("/{collection_id}/team/invites")
def make_invite(collection_id: str, body: RoleIn, request: Request, x_client_id: str | None = Header(None),
                db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id, owner=True)
    _burst("invite", x_client_id, request)
    if T.member(db, row.id, x_client_id) is None:
        raise HTTPException(409, "Say what the team should call you first.")
    try:
        token, inv = T.invite(db, row, body.role, x_client_id)
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    return {**T.invite_dict(inv), "token": token}


@router.delete("/{collection_id}/team/invites/{invite_id}")
def revoke_invite(collection_id: str, invite_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id, owner=True)
    try:
        T.revoke_invite(db, row, invite_id)
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    return {"success": True}


@router.patch("/{collection_id}/team/members/{member_id}")
def change_role(collection_id: str, member_id: str, body: RoleIn, x_client_id: str | None = Header(None),
                db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id, owner=True)
    try:
        T.set_role(db, row, member_id, body.role)
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    return _team(db, row, x_client_id)


@router.delete("/{collection_id}/team/members/{member_id}")
def remove_member(collection_id: str, member_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id)
    try:
        T.remove(db, row, member_id, x_client_id)
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    return {"success": True}


# ── Comments ──

@router.get("/{collection_id}/comments")
def list_comments(collection_id: str, doc_id: str | None = None, x_client_id: str | None = Header(None),
                  db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id)
    threads = T.comments(db, row, x_client_id, doc_id)
    if not doc_id:
        T.mark_seen(db, row.id, x_client_id)
        db.commit()
    return {"threads": threads}


@router.post("/{collection_id}/comments")
def add_comment(collection_id: str, body: CommentIn, request: Request, x_client_id: str | None = Header(None),
                db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id)
    _burst("comment", x_client_id, request)
    try:
        c = T.add_comment(db, row, x_client_id, body.body, parent_id=body.parent_id, doc_id=body.doc_id, chunk_id=body.chunk_id)
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    return {"id": c.id, "threads": T.comments(db, row, x_client_id)}


@router.patch("/{collection_id}/comments/{comment_id}")
def change_comment(collection_id: str, comment_id: str, body: CommentPatch, x_client_id: str | None = Header(None),
                   db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id)
    try:
        if body.body is not None:
            T.edit_comment(db, row, x_client_id, comment_id, body.body)
        if body.resolved is not None:
            T.resolve(db, row, comment_id, body.resolved)
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    return {"threads": T.comments(db, row, x_client_id)}


@router.delete("/{collection_id}/comments/{comment_id}")
def delete_comment(collection_id: str, comment_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    row = _get(db, collection_id, x_client_id)
    try:
        T.delete_comment(db, row, x_client_id, comment_id)
        db.commit()
    except T.TeamError as e:
        raise _fail(db, e) from e
    return {"threads": T.comments(db, row, x_client_id)}
