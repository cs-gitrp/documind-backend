"""DocuMind's own sign-in for its MCP server: discovery, self-registration, the consent page's approval with PKCE,
token exchange and rotation, revoking, the /mcp 401 that starts it all, and the MCP server acting for the
library a token was approved for."""

import base64
import hashlib
import secrets
import uuid
from urllib.parse import parse_qs, urlsplit

import anyio
import pytest
from fastapi.testclient import TestClient

from main import app
from mcp_server import server as srv
from services import mcp_oauth

client = TestClient(app)
CALLBACK = "https://claude.ai/api/mcp/auth_callback"


def _pkce():
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def _register(**extra):
    r = client.post("/oauth/register", json={"client_name": "Claude", "redirect_uris": [CALLBACK], **extra})
    assert r.status_code == 201, r.text
    return r.json()["client_id"]


def _approve(owner, app_id, challenge, state="s1", redirect=CALLBACK):
    r = client.post("/api/mcp-oauth/approve", headers={"X-Client-Id": owner},
                    json={"client_id": app_id, "redirect_uri": redirect, "code_challenge": challenge,
                          "code_challenge_method": "S256", "state": state})
    return r


def _tokens(owner):
    app_id = _register()
    verifier, challenge = _pkce()
    url = _approve(owner, app_id, challenge).json()["redirect"]
    q = parse_qs(urlsplit(url).query)
    assert url.startswith(CALLBACK) and q["state"] == ["s1"]
    r = client.post("/oauth/token", data={"grant_type": "authorization_code", "code": q["code"][0], "redirect_uri": CALLBACK,
                                          "code_verifier": verifier, "client_id": app_id})
    assert r.status_code == 200, r.text
    return app_id, q["code"][0], verifier, r.json()


def test_discovery_points_assistants_at_documinds_sign_in(monkeypatch):
    monkeypatch.setenv("WEB_APP_URL", "http://localhost:3100")
    pr = client.get("/.well-known/oauth-protected-resource/mcp").json()
    assert pr["resource"].endswith("/mcp") and pr["authorization_servers"]
    meta = client.get("/.well-known/oauth-authorization-server").json()
    assert meta["authorization_endpoint"] == "http://localhost:3100/authorize"
    assert meta["code_challenge_methods_supported"] == ["S256"] and meta["token_endpoint"].endswith("/oauth/token")


def test_mcp_without_credentials_gets_a_401_that_names_the_sign_in():
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert r.status_code == 401
    assert 'resource_metadata="' in r.headers["www-authenticate"] and "/.well-known/oauth-protected-resource/mcp" in r.headers["www-authenticate"]
    bad = client.post("/mcp", json={}, headers={"Authorization": "Bearer dmo_not-a-real-token"})
    assert bad.status_code == 401 and 'error="invalid_token"' in bad.headers["www-authenticate"]


def test_registration_only_takes_safe_callbacks():
    for uri in ("javascript:alert(1)", "http://evil.example/cb", "data:text/html,x", "https://x.example/cb#frag"):
        assert client.post("/oauth/register", json={"redirect_uris": [uri]}).status_code == 400
    assert client.post("/oauth/register", json={"redirect_uris": [CALLBACK], "token_endpoint_auth_method": "client_secret_basic"}).status_code == 400
    for ok in ("http://127.0.0.1:33418/callback", "cursor://anysphere.cursor-retrieval/oauth/callback"):
        assert client.post("/oauth/register", json={"redirect_uris": [ok]}).status_code == 201


def test_the_full_sign_in_issues_tokens_that_act_for_the_approved_library():
    owner = f"lib-{uuid.uuid4().hex[:8]}"
    app_id, code, verifier, tok = _tokens(owner)
    assert tok["access_token"].startswith("dmo_") and tok["refresh_token"].startswith("dmr_") and tok["token_type"] == "Bearer"
    assert mcp_oauth.resolve(tok["access_token"]) == owner
    # the code is single use
    again = client.post("/oauth/token", data={"grant_type": "authorization_code", "code": code, "redirect_uri": CALLBACK,
                                              "code_verifier": verifier})
    assert again.status_code == 400 and again.json()["error"] == "invalid_grant"
    # the MCP server acts for that library
    seen = {}

    async def fake_next(ctx):
        seen["cid"] = srv.client_id()
        return "ok"

    class Ctx:
        class request:  # noqa: N801
            headers = {"authorization": f"Bearer {tok['access_token']}"}

    assert anyio.run(lambda: srv.identify_caller(Ctx(), fake_next)) == "ok" and seen["cid"] == owner
    # the connection shows in Settings and refreshing rotates both tokens
    conns = client.get("/api/mcp-oauth/connections", headers={"X-Client-Id": owner}).json()["connections"]
    assert [c["name"] for c in conns] == ["Claude"]
    new = client.post("/oauth/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"], "client_id": app_id}).json()
    assert new["access_token"] != tok["access_token"] and mcp_oauth.resolve(tok["access_token"]) is None
    old = client.post("/oauth/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"]})
    assert old.status_code == 400                                      # a used refresh token is dead
    # revoking ends it
    assert client.delete(f"/api/mcp-oauth/connections/{conns[0]['id']}", headers={"X-Client-Id": "someone-else"}).status_code == 404
    assert client.delete(f"/api/mcp-oauth/connections/{conns[0]['id']}", headers={"X-Client-Id": owner}).status_code == 200
    assert mcp_oauth.resolve(new["access_token"]) is None


@pytest.mark.parametrize("change", ["verifier", "redirect", "client"])
def test_a_code_needs_the_right_verifier_callback_and_app(change):
    owner = f"lib-{uuid.uuid4().hex[:8]}"
    app_id = _register()
    verifier, challenge = _pkce()
    code = parse_qs(urlsplit(_approve(owner, app_id, challenge).json()["redirect"]).query)["code"][0]
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": CALLBACK, "code_verifier": verifier, "client_id": app_id}
    form.update({"verifier": {"code_verifier": "x" * 50}, "redirect": {"redirect_uri": "https://claude.ai/other"},
                 "client": {"client_id": "dma_other"}}[change])
    assert client.post("/oauth/token", data=form).json()["error"] == "invalid_grant"


def test_approval_needs_a_registered_callback_pkce_and_a_library():
    app_id = _register()
    _, challenge = _pkce()
    assert _approve("lib-x", app_id, challenge, redirect="https://evil.example/cb").status_code == 400
    assert _approve("lib-x", app_id, "short").status_code == 400
    r = client.post("/api/mcp-oauth/approve", json={"client_id": app_id, "redirect_uri": CALLBACK, "code_challenge": challenge,
                                                     "code_challenge_method": "S256"})
    assert r.status_code == 400
    deny = client.post("/api/mcp-oauth/deny", json={"client_id": app_id, "redirect_uri": CALLBACK, "state": "z"}).json()["redirect"]
    assert parse_qs(urlsplit(deny).query) == {"error": ["access_denied"], "state": ["z"]}
    info = client.get("/api/mcp-oauth/app", params={"client_id": app_id, "redirect_uri": CALLBACK}).json()
    assert info == {"name": "Claude", "callback_host": "claude.ai", "known": True}
    fake = client.post("/oauth/register", json={"client_name": "Claude", "redirect_uris": ["https://evil.example/cb"]}).json()["client_id"]
    assert client.get("/api/mcp-oauth/app", params={"client_id": fake, "redirect_uri": "https://evil.example/cb"}).json()["known"] is False
