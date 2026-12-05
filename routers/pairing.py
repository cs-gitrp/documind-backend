"""
D4 pairing: connect the browser extension to this browser's library (services/pairing.py).

POST /api/pair/start   (X-Client-Id)  -> {"code": "XXXX-XXXX", "expires_in": 600}
POST /api/pair/claim   {"code": ...}  -> {"client_id": ...}   (single use; rate-limited per IP)
"""

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel

from services import features, limits, pairing

router = APIRouter(prefix="/api/pair", tags=["pairing"])
features.register("pairing", default=True)


class Claim(BaseModel):
    code: str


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
    return {"client_id": client_id}
