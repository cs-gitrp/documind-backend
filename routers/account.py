"""
A1 optional sign-in: the account itself (services/accounts.py; identity comes from services/account_middleware.py).

GET    /api/account                 -> {"signed_in": false} or {"signed_in": true, "provider", "created_at", "links"}
POST   /api/account/claim           -> moves this browser's anonymous documents, chats and links into the account
DELETE /api/account                 -> deletes the account and everything in it
GET    /api/account/links           -> linked extensions and assistants
POST   /api/account/links {label}   -> a new device key, shown once (label: extension | assistant)
DELETE /api/account/links/{id}      -> unlink one
"""

from typing import Literal

import anyio
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from services import accounts, features

router = APIRouter(prefix="/api/account", tags=["account"])
features.register("accounts", default=True)       # shown only when the server also has API_AUTH_SECRET


def _account(x_client_id: str | None) -> str:
    if not accounts.is_account(x_client_id):
        raise HTTPException(401, "Sign in first.")
    return x_client_id


class NewLink(BaseModel):
    label: Literal["extension", "assistant"]


@router.get("")
@router.get("/")
def get_account(x_client_id: str | None = Header(None)):
    if not accounts.is_account(x_client_id):
        return {"signed_in": False, "enabled": accounts.enabled()}
    from models.database import SessionLocal

    db = SessionLocal()
    try:
        user = db.get(accounts.User, x_client_id)
    finally:
        db.close()
    return {"signed_in": True, "enabled": True, "provider": user.provider if user else None,
            "created_at": user.created_at.isoformat() if user and user.created_at else None,
            "links": accounts.list_links(x_client_id)}


@router.post("/claim")
async def claim(x_client_id: str | None = Header(None), x_documind_device: str | None = Header(None)):
    owner = _account(x_client_id)
    moved = await anyio.to_thread.run_sync(accounts.claim_device, owner, x_documind_device or "")
    return {"moved": moved}


@router.delete("")
@router.delete("/")
async def delete(x_client_id: str | None = Header(None)):
    owner = _account(x_client_id)
    return {"deleted": await anyio.to_thread.run_sync(accounts.delete_account, owner)}


@router.get("/links")
def links(x_client_id: str | None = Header(None)):
    return {"links": accounts.list_links(_account(x_client_id))}


@router.post("/links")
def new_link(body: NewLink, x_client_id: str | None = Header(None)):
    return accounts.create_link(_account(x_client_id), body.label)


@router.delete("/links/{link_id}")
def unlink(link_id: str, x_client_id: str | None = Header(None)):
    if not accounts.revoke_link(_account(x_client_id), link_id):
        raise HTTPException(404, "That link wasn't found.")
    return {"success": True}
