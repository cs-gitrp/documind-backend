"""
A1: turn "who is calling" into the owner every route already filters by (services/accounts.py).

Runs on /api/* before any route, so no route has to know about accounts:

  * `Authorization: Bearer <sign-in token>` (the web app, signed in): verified; X-Client-Id becomes the account
    key, and the browser's own anonymous id moves to X-Documind-Device (the claim endpoint reads it).
  * `X-Client-Id: dvl_...` (a linked extension or assistant): becomes the account it belongs to.
  * `X-Client-Id: acct_...` or another reserved id (such as the demo owner) without a token: refused.
  * Anything else, an anonymous browser: passed through unchanged.

A refused token gets 401 with a readable `detail`. CORS sits outside this middleware, so the browser can read it.
/mcp is not touched: the MCP server resolves its own bearer key (mcp_server/server.py).
"""

from __future__ import annotations

import anyio
from starlette.responses import JSONResponse

from services import accounts

_DROP = (b"x-client-id", b"x-documind-device", b"authorization")
# Endpoints that don't act for a caller. Claiming a pairing code is how an unlinked extension recovers.
ANONYMOUS_PATHS = {"/api/pair/claim", "/api/telegram/webhook"}   # the webhook checks its own secret
# Operator endpoints: their Authorization header is the ADMIN_TOKEN (routers/eval.py require_admin), not a sign-in,
# so it is passed through untouched; X-Client-Id is still resolved as usual.
OPERATOR_PREFIXES = ("/api/eval",)


class AccountMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/api/"):
            return await self.app(scope, receive, send)
        if scope["path"] in ANONYMOUS_PATHS:      # never acts for anyone: a stale or revoked key mustn't block it
            headers = [(k, v) for k, v in scope.get("headers") or [] if k not in _DROP]
            return await self.app({**scope, "headers": headers}, receive, send)
        headers = scope.get("headers") or []

        def get(name: bytes) -> str:
            return next((v.decode("latin-1") for k, v in headers if k == name), "").strip()

        auth, cid = get(b"authorization"), get(b"x-client-id")
        operator = scope["path"].startswith(OPERATOR_PREFIXES)
        if operator:
            auth = ""
        device = None
        try:
            if auth[:7].lower() == "bearer ":
                claims = accounts.verify_token(auth[7:].strip())
                owner = await anyio.to_thread.run_sync(accounts.ensure_user, claims)
                device = cid if cid and not accounts.is_reserved(cid) else None
            elif cid.startswith(accounts.LINK_PREFIX):
                owner = await anyio.to_thread.run_sync(accounts.resolve_client, cid)
            elif cid:
                owner = accounts.resolve_client(cid)          # refuses reserved ids; no database needed
            else:
                return await self.app(scope, receive, send)
        except accounts.AuthError as e:
            return await JSONResponse({"detail": str(e)}, status_code=401)(scope, receive, send)
        rewritten = [(k, v) for k, v in headers if k not in _DROP or (operator and k == b"authorization")]
        rewritten.append((b"x-client-id", owner.encode("latin-1")))
        if device:
            rewritten.append((b"x-documind-device", device.encode("latin-1")))
        return await self.app({**scope, "headers": rewritten}, receive, send)
