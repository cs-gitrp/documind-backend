"""
The /mcp door: a request with no credentials, or with an OAuth access token that is unknown or expired, gets a 401
whose WWW-Authenticate header points at DocuMind's protected-resource metadata (RFC 9728). That is how Claude.ai,
ChatGPT and other assistants learn to start DocuMind's sign-in (services/mcp_oauth.py), and to refresh a token.
Library ids and device keys (Settings → Connect an AI assistant) pass through unchanged, as before.
"""

from __future__ import annotations

import json

import anyio
from starlette.requests import Request


class McpAuthGate:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "") if scope["type"] == "http" else ""
        if not (path == "/mcp" or path.startswith("/mcp/")) or scope.get("method") == "OPTIONS":
            return await self.app(scope, receive, send)
        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers") or []}
        auth = headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not token and not headers.get("x-documind-client"):
            return await self._challenge(scope, send, "")
        if token.startswith("dmo_"):
            from services import mcp_oauth

            if await anyio.to_thread.run_sync(mcp_oauth.resolve, token) is None:
                return await self._challenge(scope, send, "invalid_token")
        return await self.app(scope, receive, send)

    async def _challenge(self, scope, send, error: str):
        from routers.mcp_oauth import api_base

        meta = f"{api_base(Request(scope))}/.well-known/oauth-protected-resource/mcp"
        value = f'Bearer resource_metadata="{meta}"' + (f', error="{error}"' if error else "")
        body = json.dumps({"error": error or "unauthorized",
                           "error_description": "Connect DocuMind: sign in through your assistant, or send your library key."}).encode()
        await send({"type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"), (b"www-authenticate", value.encode()),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
