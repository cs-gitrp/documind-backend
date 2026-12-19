"""
D4 pairing: connect the browser extension to this browser's library (services/pairing.py).

POST /api/pair/start   (X-Client-Id)  -> {"code": "XXXX-XXXX", "expires_in": 600}
POST /api/pair/claim   {"code": ...}  -> {"client_id": ...}   (single use; rate-limited per IP)

A1: when the code was shown by a signed-in web app, the extension gets a device key (dvl_..., revocable from
Settings) instead of the account key, and uses it as its X-Client-Id like any client id.
"""

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel

from services import accounts, features, limits, pairing

router = APIRouter(prefix="/api/pair", tags=["pairing"])
features.register("pairing", default=True)


class Claim(BaseModel):
    code: str
    library: str | None = None      # the extension's own anonymous library, the first time it pairs: what's in it comes along


@router.post("/start")
def start(x_client_id: str | None = Header(None)):
    if not x_client_id:
        raise HTTPException(400, "This browser has no DocuMind id yet; reload the app.")
    code, ttl = pairing.start(x_client_id)
    return {"code": code, "expires_in": ttl}


@router.post("/claim")
def claim(body: Claim, request: Request):
    if limits.enabled():                         # guessing codes: a few tries a minute per IP
        limits._check_burst("pair", [("ip", request.client.host if request.client else "unknown")])
    client_id = pairing.claim(body.code)
    if client_id is None:
        raise HTTPException(404, "That code isn't valid or has expired. Show a new code in DocuMind's Settings.")
    if body.library:
        accounts.bring_over(client_id, body.library)
    if accounts.is_account(client_id):
        client_id = accounts.create_link(client_id, "extension")["key"]
    return {"client_id": client_id}
