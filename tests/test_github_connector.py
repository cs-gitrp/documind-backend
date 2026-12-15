"""GitHub connector: sign-in with DocuMind's GitHub OAuth app (repo scope, PKCE, no self-registration), issues opened
only through the approve endpoint and its rule, searches limited to the person's own repositories, docs read in
full, and a revoked token turning the link into "expired"."""

import base64
import json
import os
import uuid
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_AUTH_SECRET", "test-secret-" + "x" * 40)
os.environ.setdefault("CORS_ORIGINS", "http://localhost:3100")

from main import app  # noqa: E402
from models.database import init_db  # noqa: E402
from services.connectors import apps_search, assistant, github, oauth, store  # noqa: E402

init_db()
client = TestClient(app)
WEB = "http://localhost:3100/connectors"


class FakeGitHub:
    def __init__(self):
        self.token_forms: list[dict] = []
        self.issues: list[dict] = []
        self.queries: list[str] = []
        self.revoked = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        if str(url).startswith("https://github.com/login/oauth/access_token"):
            self.token_forms.append({k: v[0] for k, v in parse_qs(request.content.decode()).items()})
            return httpx.Response(200, json={"access_token": "gho_test", "token_type": "bearer", "scope": "repo"})
        if url.host != "api.github.com":
            return httpx.Response(404)
        if self.revoked:
            return httpx.Response(401, json={"message": "Bad credentials"})
        assert request.headers["authorization"] == "Bearer gho_test"
        p = url.path
        if p == "/user":
            return httpx.Response(200, json={"login": "octo"})
        if p == "/user/repos":
            return httpx.Response(200, json=[{"full_name": "octo/app", "private": True, "has_issues": True},
                                             {"full_name": "octo/old", "archived": True}])
        if p == "/search/issues":
            q = url.params["q"]
            self.queries.append(q)
            if "login" in q and "involves:octo" in q:
                return httpx.Response(200, json={"items": [{"number": 7, "title": "Login fails on Safari", "state": "open",
                    "body": "Steps: open <b>login</b> page in Safari. <!-- hidden -->", "html_url": "https://github.com/octo/app/issues/7",
                    "repository_url": "https://api.github.com/repos/octo/app"}]})
            return httpx.Response(200, json={"items": []})
        if p == "/search/code":
            assert "user:octo" in url.params["q"] and "extension:md" in url.params["q"]
            return httpx.Response(200, json={"items": [{"path": "docs/login.md", "html_url": "https://github.com/octo/app/blob/main/docs/login.md",
                                                        "repository": {"full_name": "octo/app"}}]})
        if p == "/repos/octo/app/contents/docs/login.md":
            text = "# Login\n\nSafari needs third-party cookies enabled for the login flow to work."
            return httpx.Response(200, json={"encoding": "base64", "content": base64.b64encode(text.encode()).decode()})
        if p == "/repos/octo/app/issues" and request.method == "POST":
            body = json.loads(request.content)
            self.issues.append(body)
            return httpx.Response(201, json={"number": 42, "html_url": "https://github.com/octo/app/issues/42"})
        return httpx.Response(404, json={"message": "Not Found"})


@pytest.fixture()
def gh(monkeypatch):
    fake = FakeGitHub()
    transport = httpx.MockTransport(fake.handler)
    real = httpx.Client
    monkeypatch.setattr(oauth, "_client", lambda: real(transport=transport))
    monkeypatch.setattr(github.httpx, "Client", lambda **kw: real(transport=transport, **kw))
    monkeypatch.setenv("GITHUB_ID", "gh-client")
    monkeypatch.setenv("GITHUB_SECRET", "gh-secret")
    return fake


def _connect(owner: str) -> dict:
    r = client.post("/api/connectors/github/connect", json={"return_to": WEB}, headers={"X-Client-Id": owner})
    assert r.status_code == 200, r.text
    u = urlsplit(r.json()["url"])
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    back = client.get("/api/connectors/github/callback", params={"code": "c", "state": q["state"]}, follow_redirects=False)
    assert back.status_code == 303 and "connected=1" in back.headers["location"]
    return {"host": u.netloc, **q}


def test_signing_in_uses_documinds_github_app(gh):
    owner = f"gh-{uuid.uuid4().hex[:8]}"
    q = _connect(owner)
    assert q["host"] == "github.com" and q["client_id"] == "gh-client" and q["scope"] == "repo"
    assert q["code_challenge_method"] == "S256" and "resource" not in q
    assert gh.token_forms[-1]["client_secret"] == "gh-secret" and "resource" not in gh.token_forms[-1]
    link = store.get_link(owner, "github")
    assert link.status == "connected" and link.label == "octo" and "gho_test" not in (link.secret or "")
    tools = {t["id"]: t["mode"] for t in client.get("/api/connectors/github/tools", headers={"X-Client-Id": owner}).json()["tools"]}
    assert tools == {"search": "on", "docs": "on", "issue": "ask"}
    assert "Yes, **GitHub** (octo) is connected." in assistant.status_reply(owner, "is github connected?")


def test_issues_open_only_through_approval_and_respect_the_rule(gh):
    owner = f"gh-{uuid.uuid4().hex[:8]}"
    _connect(owner)
    h = {"X-Client-Id": owner}
    repos = client.get("/api/connectors/github/repos", headers=h).json()["repos"]
    assert repos == [{"id": "octo/app", "name": "octo/app", "private": True}]          # archived ones left out
    assert client.post("/api/connectors/github/tasks", json={"title": "Fix login"}, headers=h).status_code == 400
    r = client.post("/api/connectors/github/tasks", json={"title": "Fix login", "description": "From DocuMind", "repo": "octo/app"}, headers=h)
    assert r.status_code == 200 and r.json() == {"url": "https://github.com/octo/app/issues/42", "key": "#42"}
    assert gh.issues == [{"title": "Fix login", "body": "From DocuMind"}]
    bad = client.post("/api/connectors/github/tasks", json={"title": "x", "repo": "../../etc"}, headers=h)
    assert bad.status_code == 502 and len(gh.issues) == 1
    client.put("/api/connectors/github/rules", json={"tool": "issue", "mode": "off"}, headers=h)
    r = client.post("/api/connectors/github/tasks", json={"title": "Blocked", "repo": "octo/app"}, headers=h)
    assert r.status_code == 403 and len(gh.issues) == 1


def test_answers_search_own_issues_and_docs_only(gh):
    owner = f"gh-{uuid.uuid4().hex[:8]}"
    _connect(owner)
    assert "github" in apps_search.ready_apps(owner) and apps_search.mentions_app("any github issue about login?")
    pages = apps_search._github(owner, apps_search.keywords("Why does login fail on Safari?"))
    assert [p.site for p in pages] == ["GitHub", "GitHub"] and all(p.provider == "github" for p in pages)
    assert "<b>" not in pages[0].text and "hidden" not in pages[0].text and "third-party cookies" in pages[1].text
    assert all("involves:octo" in q or "user:octo" in q for q in gh.queries)        # never all of GitHub
    client.put("/api/connectors/github/rules", json={"tool": "docs", "mode": "off"}, headers={"X-Client-Id": owner})
    assert len(apps_search._github(owner, "login Safari")) == 1
    client.put("/api/connectors/github/rules", json={"tool": "search", "mode": "off"}, headers={"X-Client-Id": owner})
    assert "github" not in apps_search.ready_apps(owner)


def test_a_revoked_token_marks_the_link_expired(gh):
    owner = f"gh-{uuid.uuid4().hex[:8]}"
    _connect(owner)
    gh.revoked = True
    r = client.get("/api/connectors/github/repos", headers={"X-Client-Id": owner})
    assert r.status_code == 409 and store.get_link(owner, "github").status == "expired"
