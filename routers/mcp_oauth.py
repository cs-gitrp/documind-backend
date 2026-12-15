"""
OAuth for DocuMind's MCP server (services/mcp_oauth.py): what assistants such as Claude.ai use to connect.

GET    /.well-known/oauth-protected-resource[/mcp]   which server signs people in for /mcp
GET    /.well-known/oauth-authorization-server        its endpoints (the consent page is in the web app)
POST   /oauth/register                                an assistant registers itself
POST   /oauth/token                                   code or refresh token -> tokens
GET    /api/mcp-oauth/app                             the consent page: which assistant is asking
POST   /api/mcp-oauth/approve | /deny                 the person's answer -> where to send the browser
GET    /api/mcp-oauth/connections                     assistants this library approved
DELETE /api/mcp-oauth/connections/{id}                revoke one
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from services import mcp_oauth

router = APIRouter(tags=["mcp-oauth"])


def api_base(request: Request) -> str:
    base = os.getenv("PUBLIC_API_URL", "").strip().rstrip("/")
    if not base and os.getenv("PUBLIC_HOSTNAME", "").strip():
        base = f"https://{os.environ['PUBLIC_HOSTNAME'].strip()}"
    return base or str(request.base_url).rstrip("/")


def web_base() -> str:
    return os.getenv("WEB_APP_URL", "").strip().rstrip("/") or "https://documind-ai-ashy-ten.vercel.app"


def resource_metadata(request: Request) -> dict:
    base = api_base(request)
    return {"resource": f"{base}/mcp", "authorization_servers": [base], "scopes_supported": [mcp_oauth.SCOPE],
            "bearer_methods_supported": ["header"], "resource_name": "DocuMind"}


@router.get("/.well-known/oauth-protected-resource")
@router.get("/.well-known/oauth-protected-resource/mcp")
def protected_resource(request: Request):
    return resource_metadata(request)


@router.get("/.well-known/oauth-authorization-server")
@router.get("/.well-known/oauth-authorization-server/mcp")
def authorization_server(request: Request):
    base = api_base(request)
    return {"issuer": base, "authorization_endpoint": f"{web_base()}/authorize", "token_endpoint": f"{base}/oauth/token",
            "registration_endpoint": f"{base}/oauth/register", "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"], "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"], "scopes_supported": [mcp_oauth.SCOPE]}


def _error(e: mcp_oauth.OAuthFailure, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": e.code, "error_description": str(e)}, status_code=status,
                        headers={"Cache-Control": "no-store"})


@router.post("/oauth/register")
async def register(request: Request):
    from services.limits import check_and_count

    check_and_count("register", None, request.client.host if request.client else None)
    if int(request.headers.get("content-length") or 0) > 16_384:
        return JSONResponse({"error": "invalid_client_metadata", "error_description": "Too large."}, status_code=400)
    try:
        meta = await request.json()
    except ValueError:
        meta = None
    if not isinstance(meta, dict):
        return JSONResponse({"error": "invalid_client_metadata", "error_description": "Send JSON."}, status_code=400)
    try:
        return JSONResponse(mcp_oauth.register(meta), status_code=201)
    except mcp_oauth.OAuthFailure as e:
        return _error(e)


@router.post("/oauth/token")
async def token(request: Request):
    form = {k: v for k, v in (await request.form()).items() if isinstance(v, str)}
    try:
        return JSONResponse(mcp_oauth.exchange(form), headers={"Cache-Control": "no-store", "Pragma": "no-cache"})
    except mcp_oauth.OAuthFailure as e:
        return _error(e)


@router.get("/api/mcp-oauth/app")
def consent_app(client_id: str, redirect_uri: str):
    try:
        app = mcp_oauth.app_for(client_id, redirect_uri)
    except mcp_oauth.OAuthFailure as e:
        raise HTTPException(400, str(e)) from e
    from urllib.parse import urlsplit

    u = urlsplit(redirect_uri)
    host = u.hostname or u.scheme
    # anyone can register an assistant under any name, so the consent page warns unless it returns somewhere known
    known = host in KNOWN_HOSTS or host in ("localhost", "127.0.0.1", "::1") or u.scheme in KNOWN_SCHEMES
    return {"name": app.name, "callback_host": host, "known": known}


KNOWN_HOSTS = {"claude.ai", "claude.com", "chatgpt.com", "chat.openai.com", "vscode.dev", "insiders.vscode.dev"}
KNOWN_SCHEMES = {"cursor", "vscode", "vscode-insiders"}


class Answer(BaseModel):
    client_id: str = Field(max_length=100)
    redirect_uri: str = Field(max_length=500)
    code_challenge: str = Field(default="", max_length=200)
    code_challenge_method: str = Field(default="", max_length=10)
    state: str | None = Field(default=None, max_length=1000)


@router.post("/api/mcp-oauth/approve")
def approve(body: Answer, x_client_id: str | None = Header(None)):
    """The consent page's Allow. The X-Client-Id header (a custom header, so another site can't send it) says which
    library; with an account, the sign-in middleware has already swapped it for the account's owner id."""
    try:
        return {"redirect": mcp_oauth.approve(x_client_id or "", body.client_id, body.redirect_uri, body.code_challenge,
                                              body.code_challenge_method, body.state)}
    except mcp_oauth.OAuthFailure as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/mcp-oauth/deny")
def deny(body: Answer):
    try:
        mcp_oauth.app_for(body.client_id, body.redirect_uri)
    except mcp_oauth.OAuthFailure as e:
        raise HTTPException(400, str(e)) from e
    return {"redirect": mcp_oauth.deny_url(body.redirect_uri, body.state)}


@router.get("/api/mcp-oauth/connections")
def connections(x_client_id: str | None = Header(None)):
    return {"connections": mcp_oauth.connections(x_client_id) if x_client_id else []}


@router.delete("/api/mcp-oauth/connections/{family}")
def revoke(family: str, x_client_id: str | None = Header(None)):
    if not x_client_id or not mcp_oauth.revoke(x_client_id, family):
        raise HTTPException(404, "No such connection.")
    return {"success": True}
