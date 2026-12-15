"""
Sign-in for DocuMind's own MCP server ("inside other assistants"), so Claude.ai, ChatGPT, Claude Code or Cursor can
add DocuMind as a connector without anyone copying an id:

  1. Discovery: /.well-known/oauth-protected-resource/mcp names DocuMind as the authorization server, and
     /.well-known/oauth-authorization-server lists its endpoints (RFC 9728, RFC 8414).
  2. The assistant registers itself (RFC 7591); only https callbacks, loopback http, or an app's own scheme.
  3. The person approves on DocuMind's consent page (the web app), signed in to their library; the page asks the API
     for a single-use code bound to the app, the callback and the PKCE challenge (S256 only).
  4. The code becomes an access token (1 day) and a refresh token (90 days, rotated on use). Only hashes are stored.
     A token acts for the library it was approved for; tokens move with it on sign-in and go with account deletion.
     Revoking one connection (Settings → Connect an AI assistant) revokes every token it was given.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import re
import secrets
import uuid
from urllib.parse import urlencode, urlsplit

from sqlalchemy import Column, DateTime, Index, String, Text

from models.database import Base, SessionLocal

ACCESS_PREFIX, REFRESH_PREFIX = "dmo_", "dmr_"
CODE_TTL = dt.timedelta(minutes=10)
ACCESS_TTL = dt.timedelta(days=1)
REFRESH_TTL = dt.timedelta(days=90)
SCOPE = "library"


class OAuthFailure(Exception):
    """An OAuth error: `code` is the RFC 6749 error code, the message its description."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _aware(t: dt.datetime | None) -> dt.datetime | None:
    return t if t is None or t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


class McpApp(Base):
    """An assistant that registered itself (Claude, ChatGPT, Cursor…): its name and callbacks."""
    __tablename__ = "mcp_apps"
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    redirect_uris = Column(Text, nullable=False)                     # JSON list
    created_at = Column(DateTime, default=now)


class McpGrant(Base):
    """A code, access token or refresh token (hashed). `family` ties one approval's tokens together for revoking."""
    __tablename__ = "mcp_grants"
    token_hash = Column(String, primary_key=True)
    kind = Column(String, nullable=False)                            # code | access | refresh
    client_id = Column(String, nullable=False)                       # the owner (library) it acts for
    app_id = Column(String, nullable=False)
    family = Column(String, nullable=False)
    data = Column(Text)                                              # JSON: redirect_uri, challenge (codes only)
    created_at = Column(DateTime, default=now)
    expires_at = Column(DateTime, nullable=False)
    last_used_at = Column(DateTime)
    __table_args__ = (Index("ix_mcp_grants_owner", "client_id", "kind"),)


# Tables are made at startup (models.database.TABLE_MODULES), never on import: the database may not exist yet.
OWNED = (McpGrant,)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ── Registration ───────────────────────────────────────

_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]{1,40}$")


def _redirect_ok(uri: str) -> bool:
    """https anywhere; http only on loopback (desktop apps); an app's own scheme (cursor://); never script schemes."""
    p = urlsplit(uri or "")
    if not p.scheme or len(uri) > 500 or p.fragment:
        return False
    if p.scheme == "https":
        return bool(p.hostname)
    if p.scheme == "http":
        return p.hostname in ("localhost", "127.0.0.1", "::1")
    return bool(_SCHEME.match(p.scheme)) and p.scheme not in ("javascript", "data", "file", "vbscript", "blob", "about")


def register(meta: dict) -> dict:
    uris = meta.get("redirect_uris")
    if not isinstance(uris, list) or not uris or len(uris) > 10 or not all(isinstance(u, str) and _redirect_ok(u) for u in uris):
        raise OAuthFailure("invalid_redirect_uri", "Callbacks must be https, loopback http, or an app's own scheme.")
    method = meta.get("token_endpoint_auth_method", "none")
    if method != "none":
        raise OAuthFailure("invalid_client_metadata", "Only public clients (token_endpoint_auth_method none) with PKCE.")
    name = " ".join(str(meta.get("client_name") or "An AI assistant").split())[:80]
    app_id = f"dma_{secrets.token_urlsafe(16)}"
    db = SessionLocal()
    try:
        db.add(McpApp(id=app_id, name=name, redirect_uris=json.dumps(uris)))
        db.commit()
    finally:
        db.close()
    return {"client_id": app_id, "client_name": name, "redirect_uris": uris, "token_endpoint_auth_method": "none",
            "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"],
            "client_id_issued_at": int(now().timestamp())}


def app_for(app_id: str, redirect_uri: str) -> McpApp:
    db = SessionLocal()
    try:
        app = db.get(McpApp, app_id or "")
    finally:
        db.close()
    if app is None:
        raise OAuthFailure("invalid_client", "This assistant isn't registered with DocuMind. Start connecting again from the assistant.")
    if redirect_uri not in json.loads(app.redirect_uris):
        raise OAuthFailure("invalid_request", "The assistant's callback doesn't match its registration.")
    return app


# ── Approval and tokens ────────────────────────────────

def approve(owner: str, app_id: str, redirect_uri: str, challenge: str, method: str, state: str | None) -> str:
    """The person said yes on the consent page: a single-use code, sent back to the assistant's callback."""
    if not owner:
        raise OAuthFailure("access_denied", "Open DocuMind first so it knows which library to connect.")
    app_for(app_id, redirect_uri)
    if method != "S256" or not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", challenge or ""):
        raise OAuthFailure("invalid_request", "This assistant didn't use PKCE (S256), which DocuMind requires.")
    code = secrets.token_urlsafe(32)
    db = SessionLocal()
    try:
        db.add(McpGrant(token_hash=_hash(code), kind="code", client_id=owner, app_id=app_id, family=str(uuid.uuid4()),
                        data=json.dumps({"redirect_uri": redirect_uri, "challenge": challenge}), expires_at=now() + CODE_TTL))
        db.commit()
    finally:
        db.close()
    params = {"code": code, **({"state": state} if state else {})}
    return f"{redirect_uri}{'&' if '?' in redirect_uri else '?'}{urlencode(params)}"


def deny_url(redirect_uri: str, state: str | None) -> str:
    params = {"error": "access_denied", **({"state": state} if state else {})}
    return f"{redirect_uri}{'&' if '?' in redirect_uri else '?'}{urlencode(params)}"


def _issue(db, owner: str, app_id: str, family: str) -> dict:
    access, refresh = ACCESS_PREFIX + secrets.token_urlsafe(32), REFRESH_PREFIX + secrets.token_urlsafe(32)
    db.add(McpGrant(token_hash=_hash(access), kind="access", client_id=owner, app_id=app_id, family=family, expires_at=now() + ACCESS_TTL))
    db.add(McpGrant(token_hash=_hash(refresh), kind="refresh", client_id=owner, app_id=app_id, family=family, expires_at=now() + REFRESH_TTL))
    db.commit()
    return {"access_token": access, "token_type": "Bearer", "expires_in": int(ACCESS_TTL.total_seconds()),
            "refresh_token": refresh, "scope": SCOPE}


def exchange(form: dict) -> dict:
    grant = form.get("grant_type")
    db = SessionLocal()
    try:
        if grant == "authorization_code":
            row = db.get(McpGrant, _hash(form.get("code") or ""))
            if row is None or row.kind != "code":
                raise OAuthFailure("invalid_grant", "That code isn't valid.")
            db.delete(row)                                           # single use, whatever happens next
            db.commit()
            data = json.loads(row.data or "{}")
            if _aware(row.expires_at) < now():
                raise OAuthFailure("invalid_grant", "That code has expired.")
            if form.get("client_id") and form["client_id"] != row.app_id:
                raise OAuthFailure("invalid_grant", "That code was issued to another assistant.")
            if form.get("redirect_uri") != data.get("redirect_uri"):
                raise OAuthFailure("invalid_grant", "The callback doesn't match the one approved.")
            verifier = form.get("code_verifier") or ""
            calc = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
            if not verifier or not secrets.compare_digest(calc, data.get("challenge", "")):
                raise OAuthFailure("invalid_grant", "The PKCE verifier doesn't match.")
            return _issue(db, row.client_id, row.app_id, row.family)
        if grant == "refresh_token":
            row = db.get(McpGrant, _hash(form.get("refresh_token") or ""))
            if row is None or row.kind != "refresh" or _aware(row.expires_at) < now():
                raise OAuthFailure("invalid_grant", "Sign in to DocuMind again.")
            if form.get("client_id") and form["client_id"] != row.app_id:
                raise OAuthFailure("invalid_grant", "That token was issued to another assistant.")
            owner, app_id, family = row.client_id, row.app_id, row.family
            db.query(McpGrant).filter(McpGrant.family == family).delete()     # rotate: old access and refresh go
            db.commit()
            return _issue(db, owner, app_id, family)
        raise OAuthFailure("unsupported_grant_type", "Use authorization_code or refresh_token.")
    finally:
        db.close()


def resolve(token: str) -> str | None:
    """The library an access token acts for, or None (unknown, expired or revoked)."""
    if not token.startswith(ACCESS_PREFIX):
        return None
    db = SessionLocal()
    try:
        row = db.get(McpGrant, _hash(token))
        if row is None or row.kind != "access" or _aware(row.expires_at) < now():
            return None
        if row.last_used_at is None or now() - _aware(row.last_used_at) > dt.timedelta(minutes=5):
            row.last_used_at = now()
            db.commit()
        return row.client_id
    finally:
        db.close()


def connections(owner: str) -> list[dict]:
    """The assistants this library approved, one per approval, for Settings."""
    db = SessionLocal()
    try:
        rows = db.query(McpGrant).filter(McpGrant.client_id == owner, McpGrant.kind == "refresh").all()
        names = {a.id: a.name for a in db.query(McpApp).filter(McpApp.id.in_({r.app_id for r in rows})).all()} if rows else {}
        used = {r.family: _aware(r.last_used_at) for r in db.query(McpGrant).filter(
            McpGrant.client_id == owner, McpGrant.kind == "access").all()}
        return [{"id": r.family, "name": names.get(r.app_id, "An AI assistant"), "connected_at": _aware(r.created_at).isoformat(),
                 "last_used_at": used[r.family].isoformat() if used.get(r.family) else None} for r in rows]
    finally:
        db.close()


def revoke(owner: str, family: str) -> bool:
    db = SessionLocal()
    try:
        n = db.query(McpGrant).filter(McpGrant.client_id == owner, McpGrant.family == family).delete()
        db.commit()
        return n > 0
    finally:
        db.close()
