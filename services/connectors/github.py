"""
GitHub: find issues, pull requests and docs in the person's repositories while answering, and open an issue from an
action item or an answer (only from the person's Approve on a preview).

This uses GitHub's REST API with the token from DocuMind's GitHub OAuth app. (GitHub's hosted MCP server documents
personal tokens and hosts' own OAuth, not third-party OAuth-app tokens, so the REST API is the dependable route.)
Searches are limited to repositories the person owns or takes part in, never all of GitHub.
"""

from __future__ import annotations

import base64
import re
from urllib.parse import quote

import httpx

from services.connectors import mcp_client, store

API = "https://api.github.com"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)
SEARCH, DOCS, ISSUE = "search", "docs", "issue"
HEADERS = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "DocuMind"}


def _request(owner: str, method: str, path: str, **kw) -> dict | list:
    link_id, tokens = mcp_client._tokens(owner, "github", "")
    try:
        with httpx.Client(timeout=TIMEOUT) as http:
            r = http.request(method, f"{API}{path}", headers={**HEADERS, "Authorization": f"Bearer {tokens['access_token']}"}, **kw)
    except httpx.HTTPError as e:
        raise mcp_client.ConnectorError("GitHub couldn't be reached. Try again in a minute.") from e
    if r.status_code == 401:                       # GitHub OAuth-app tokens don't refresh: a 401 means revoked
        store.update_tokens(link_id, None, status="expired")
        raise mcp_client.NotConnected("The connection to GitHub ended (the access was revoked). Connect again.")
    if r.status_code == 403 and r.headers.get("x-ratelimit-remaining") == "0":
        raise mcp_client.ConnectorError("GitHub's rate limit was reached. Try again in a few minutes.")
    if r.status_code >= 400:
        try:
            msg = r.json().get("message", "")
        except ValueError:
            msg = ""
        raise mcp_client.ConnectorError(f"GitHub refused: {msg[:160] or f'error {r.status_code}'}")
    store.update_tokens(link_id, None, used=True)
    return r.json() if r.content else {}


def login_for(access_token: str) -> str | None:
    """The account's login for the connection card."""
    try:
        with httpx.Client(timeout=TIMEOUT) as http:
            r = http.get(f"{API}/user", headers={**HEADERS, "Authorization": f"Bearer {access_token}"})
        return r.json().get("login") if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


def _login(owner: str) -> str:
    link = store.get_link(owner, "github")
    if link and link.label:
        return link.label
    d = _request(owner, "GET", "/user")
    return d.get("login", "") if isinstance(d, dict) else ""


def repos(owner: str, limit: int = 50) -> list[dict]:
    """Repositories the person can open issues in, most recently pushed first."""
    d = _request(owner, "GET", "/user/repos", params={"sort": "pushed", "per_page": limit,
                                                       "affiliation": "owner,collaborator,organization_member"})
    out = []
    for r in d if isinstance(d, list) else []:
        if isinstance(r, dict) and r.get("full_name") and r.get("has_issues", True) and not r.get("archived"):
            out.append({"id": r["full_name"], "name": r["full_name"], "private": bool(r.get("private"))})
    return out


_REPO = re.compile(r"^[A-Za-z0-9-]{1,39}/[A-Za-z0-9._-]{1,100}$")


def create_issue(owner: str, repo: str, title: str, body: str) -> dict:
    if not _REPO.match(repo or ""):
        raise mcp_client.ConnectorError("Choose a repository.")
    d = _request(owner, "POST", f"/repos/{repo}/issues", json={"title": title[:250], "body": body[:60_000]})
    num = d.get("number") if isinstance(d, dict) else None
    return {"url": d.get("html_url") if isinstance(d, dict) else None, "key": f"#{num}" if num else None}


def _clean(s: str) -> str:
    s = re.sub(r"<!--.*?-->", " ", s or "", flags=re.S)
    return " ".join(re.sub(r"<[^>]+>", " ", s).split())


def search(owner: str, words: str, limit: int = 5) -> list[dict]:
    """Issues and pull requests in the person's repositories matching the key words."""
    login = _login(owner)
    if not login:
        return []
    q = re.sub(r'["\\:]', " ", words).strip()
    items: list = []
    for scope in (f"involves:{login}", f"user:{login}"):
        d = _request(owner, "GET", "/search/issues", params={"q": f"{q} {scope}", "per_page": limit, "sort": "updated"})
        items = d.get("items") or [] if isinstance(d, dict) else []
        if items:
            break
    out = []
    for i in items:
        if not isinstance(i, dict):
            continue
        repo = (i.get("repository_url") or "").split("/repos/")[-1]
        kind = "Pull request" if i.get("pull_request") else "Issue"
        text = f"{i.get('title', '')}. {kind} in {repo}, {i.get('state', '')}. {_clean(i.get('body') or '')}".strip()
        out.append({"title": f"{repo}#{i.get('number')} {i.get('title', '')}".strip(), "url": i.get("html_url") or "",
                    "text": text[:6000]})
    return out


def docs(owner: str, words: str, limit: int = 2) -> list[dict]:
    """Markdown docs in the person's own repositories matching the key words, read in full (up to 20k characters)."""
    login = _login(owner)
    if not login:
        return []
    q = re.sub(r'["\\:]', " ", words).strip()[:200]
    d = _request(owner, "GET", "/search/code", params={"q": f"{q} user:{login} extension:md", "per_page": limit})
    out = []
    for hit in (d.get("items") or [] if isinstance(d, dict) else [])[:limit]:
        repo = (hit.get("repository") or {}).get("full_name")
        path = hit.get("path")
        if not (repo and path):
            continue
        if not _REPO.match(repo) or ".." in path.split("/"):
            continue
        f = _request(owner, "GET", f"/repos/{repo}/contents/{quote(path, safe='/')}")
        if not isinstance(f, dict) or f.get("encoding") != "base64":
            continue
        try:
            text = base64.b64decode(f.get("content") or "").decode("utf-8", "replace")
        except ValueError:
            continue
        out.append({"title": f"{repo}/{path}", "url": hit.get("html_url") or "", "text": text[:20_000]})
    return out
