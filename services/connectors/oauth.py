"""
OAuth for remote MCP servers, done the way the MCP authorization spec describes, so any compliant server works:

  1. Discovery: protected-resource metadata (RFC 9728) names the authorization server; its metadata (RFC 8414)
     gives the endpoints. Older servers publish the authorization-server metadata on their own origin.
  2. Dynamic client registration (RFC 7591): DocuMind registers itself once per callback URL and keeps the
     result encrypted. No app has to be created by hand.
  3. Authorization code with PKCE (S256) and a single-use state that remembers who started the sign-in.
  4. Token exchange and refresh, with the resource indicator (RFC 8707) naming the MCP server.

Apps without self-registration (Google) use DocuMind's own OAuth client instead of steps 1 and 2: see STATIC.

Only https endpoints are used (http only for localhost, in development), and every response is size-limited.
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
import time
from urllib.parse import urlencode, urlsplit

import httpx

from services.connectors import store

TIMEOUT = httpx.Timeout(15.0, connect=10.0)
CLIENT_NAME = "DocuMind"


class OAuthError(Exception):
    """A sign-in step that failed; the message is shown to the user."""


def _client() -> httpx.Client:
    return httpx.Client(timeout=TIMEOUT, follow_redirects=False, headers={"Accept": "application/json"})


def _safe(url: str) -> bool:
    p = urlsplit(url or "")
    return p.scheme == "https" or (p.scheme == "http" and p.hostname in ("localhost", "127.0.0.1"))


def _json(resp: httpx.Response) -> dict:
    if len(resp.content) > 256 * 1024:
        raise OAuthError("The app sent an unexpectedly large answer during sign-in.")
    try:
        data = resp.json()
    except ValueError as e:
        raise OAuthError("The app's sign-in answered with something DocuMind couldn't read.") from e
    if not isinstance(data, dict):
        raise OAuthError("The app's sign-in answered with something DocuMind couldn't read.")
    return data


def discover(mcp_url: str, http: httpx.Client | None = None) -> dict:
    """The authorization server's metadata (authorization, token and registration endpoints) for an MCP server."""
    own = http is None
    http = http or _client()
    try:
        u = urlsplit(mcp_url)
        origin = f"{u.scheme}://{u.netloc}"
        issuer = None
        for prm in (f"{origin}/.well-known/oauth-protected-resource{u.path.rstrip('/')}",
                    f"{origin}/.well-known/oauth-protected-resource"):
            r = http.get(prm)
            if r.status_code == 200:
                servers = _json(r).get("authorization_servers") or []
                issuer = servers[0] if servers else None
                if issuer:
                    break
        candidates = []
        if issuer:
            i = urlsplit(issuer)
            base, path = f"{i.scheme}://{i.netloc}", i.path.rstrip("/")
            candidates += [f"{base}/.well-known/oauth-authorization-server{path}",
                           f"{base}/.well-known/openid-configuration{path}",
                           f"{issuer.rstrip('/')}/.well-known/openid-configuration"]
        candidates.append(f"{origin}/.well-known/oauth-authorization-server")
        for url in dict.fromkeys(candidates):
            if not _safe(url):
                continue
            r = http.get(url)
            if r.status_code == 200:
                meta = _json(r)
                need = ("authorization_endpoint", "token_endpoint")
                if all(_safe(meta.get(k, "")) for k in need):
                    return meta
        raise OAuthError("The app's sign-in couldn't be found. Try again later.")
    except httpx.HTTPError as e:
        raise OAuthError("The app couldn't be reached to start the sign-in. Try again in a minute.") from e
    finally:
        if own:
            http.close()


def register(connector: str, meta: dict, redirect_uri: str, http: httpx.Client | None = None) -> dict:
    """This callback's client registration: reused if DocuMind already has one, else registered dynamically."""
    known = store.client_registration(connector, redirect_uri)
    if known and known.get("client_id"):
        return known
    endpoint = meta.get("registration_endpoint")
    if not endpoint or not _safe(endpoint):
        raise OAuthError("This app doesn't let DocuMind register itself, so it can't be connected yet.")
    body = {"client_name": CLIENT_NAME, "redirect_uris": [redirect_uri], "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"], "token_endpoint_auth_method": "none"}
    own = http is None
    http = http or _client()
    try:
        r = http.post(endpoint, json=body)
    except httpx.HTTPError as e:
        raise OAuthError("The app couldn't be reached to register DocuMind. Try again in a minute.") from e
    finally:
        if own:
            http.close()
    if r.status_code not in (200, 201):
        raise OAuthError("The app didn't accept DocuMind's registration. Try again later.")
    data = _json(r)
    if not data.get("client_id"):
        raise OAuthError("The app didn't accept DocuMind's registration. Try again later.")
    reg = {"client_id": data["client_id"], "client_secret": data.get("client_secret"),
           "auth_method": data.get("token_endpoint_auth_method") or ("client_secret_post" if data.get("client_secret") else "none")}
    store.save_client_registration(connector, redirect_uri, reg)
    return reg


# Apps whose sign-in uses DocuMind's own OAuth client (no dynamic registration). Keys come from the server's env.
STATIC = {
    "calendar": {"env": ("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"),
                 "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
                 "token_endpoint": "https://oauth2.googleapis.com/token",
                 # events only: add and read events, nothing about other calendars' settings or sharing
                 "scope": "https://www.googleapis.com/auth/calendar.events",
                 # a refresh token so the link keeps working after the hour-long access token ends
                 "extra": {"access_type": "offline", "prompt": "consent", "include_granted_scopes": "true"}},
    "github": {"env": ("GITHUB_ID", "GITHUB_SECRET"),        # the same GitHub OAuth app as sign-in (several redirect URIs)
               "authorization_endpoint": "https://github.com/login/oauth/authorize",
               "token_endpoint": "https://github.com/login/oauth/access_token",
               # repo: issues, pull requests and docs in private repositories too (GitHub has no read-only issues scope)
               "scope": "repo",
               "extra": {"allow_signup": "false"}},
}


def static_client(connector: str) -> dict | None:
    """DocuMind's own client for an app in STATIC, or None (not such an app, or its keys aren't set)."""
    conf = STATIC.get(connector)
    if not conf:
        return None
    cid, secret = (os.getenv(k, "").strip() for k in conf["env"])
    if not (cid and secret):
        return None
    return {"client_id": cid, "client_secret": secret, "auth_method": "client_secret_post", **conf}


def _registration(connector: str, redirect_uri: str) -> dict | None:
    return static_client(connector) or store.client_registration(connector, redirect_uri)


def _challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()


def start(connector: str, owner: str, mcp_url: str, redirect_uri: str, return_to: str,
          http: httpx.Client | None = None) -> str:
    """Begin a sign-in for this owner; returns the URL to send the browser to."""
    static = static_client(connector)
    if connector in STATIC and not static:
        raise OAuthError("This app isn't set up on this server yet.")
    meta = static or discover(mcp_url, http)
    reg = static or register(connector, meta, redirect_uri, http)
    verifier, state = secrets.token_urlsafe(48), secrets.token_urlsafe(32)
    store.save_state(state, owner, connector, {"verifier": verifier, "return_to": return_to, "redirect_uri": redirect_uri,
                                               "token_endpoint": meta["token_endpoint"]})
    params = {"response_type": "code", "client_id": reg["client_id"], "redirect_uri": redirect_uri, "state": state,
              "code_challenge": _challenge(verifier), "code_challenge_method": "S256"}
    if static:
        params.update(scope=static["scope"], **static["extra"])
    else:
        params["resource"] = mcp_url
    return f"{meta['authorization_endpoint']}?{urlencode(params)}"


def _token_request(endpoint: str, reg: dict, form: dict, http: httpx.Client | None) -> dict:
    form = {**form, "client_id": reg["client_id"]}
    auth = None
    if reg.get("client_secret"):
        if reg.get("auth_method") == "client_secret_basic":
            auth = (reg["client_id"], reg["client_secret"])
        else:
            form["client_secret"] = reg["client_secret"]
    own = http is None
    http = http or _client()
    try:
        r = http.post(endpoint, data=form, auth=auth)
    except httpx.HTTPError as e:
        raise OAuthError("The app couldn't be reached to finish the sign-in. Try again in a minute.") from e
    finally:
        if own:
            http.close()
    data = _json(r) if r.content else {}
    if r.status_code != 200 or not data.get("access_token"):
        raise OAuthError("The app didn't accept the sign-in. Try connecting again.")
    return {"access_token": data["access_token"], "refresh_token": data.get("refresh_token"),
            "expires_at": time.time() + float(data["expires_in"]) if data.get("expires_in") else None,
            "token_endpoint": endpoint, "workspace": data.get("workspace_name") or data.get("workspace", {}).get("name")
            if isinstance(data.get("workspace"), dict) else data.get("workspace_name")}


def finish(connector: str, state: str, code: str, mcp_url: str, http: httpx.Client | None = None) -> tuple[str, dict, str]:
    """Exchange the code for tokens. Returns (owner, tokens, return_to)."""
    taken = store.take_state(state, connector)
    if taken is None:
        raise OAuthError("That sign-in link has expired. Start connecting again.")
    owner, data = taken
    reg = _registration(connector, data["redirect_uri"])
    if not reg:
        raise OAuthError("That sign-in link has expired. Start connecting again.")
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": data["redirect_uri"], "code_verifier": data["verifier"]}
    if connector not in STATIC:
        form["resource"] = mcp_url
    tokens = _token_request(data["token_endpoint"], reg, form, http)
    tokens["redirect_uri"] = data["redirect_uri"]
    return owner, tokens, data["return_to"]


def refresh(connector: str, tokens: dict, mcp_url: str, http: httpx.Client | None = None) -> dict:
    """New tokens from the refresh token (the old refresh token is replaced when the server rotates it)."""
    if not tokens.get("refresh_token"):
        raise OAuthError("The connection expired. Connect again.")
    reg = _registration(connector, tokens.get("redirect_uri", ""))
    if not reg:
        raise OAuthError("The connection expired. Connect again.")
    form = {"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"]}
    if connector not in STATIC:
        form["resource"] = mcp_url
    new = _token_request(tokens["token_endpoint"], reg, form, http)
    new["refresh_token"] = new.get("refresh_token") or tokens["refresh_token"]
    new["redirect_uri"] = tokens.get("redirect_uri")
    new["workspace"] = new.get("workspace") or tokens.get("workspace")
    return new
