"""
Connectors API (services/connectors): the catalogue with this owner's state, connecting through OAuth, rules,
activity, and the Notion pilot's actions.

GET    /api/connectors                      catalogue + this owner's connections and rules
POST   /api/connectors/{id}/connect         {return_to} -> {url} to send the browser to
GET    /api/connectors/{id}/callback        the app returns here; then back to the web app
DELETE /api/connectors/{id}                 disconnect (the sign-in is deleted)
PUT    /api/connectors/{id}/rules           {tool, mode}
GET    /api/connectors/{id}/activity
POST   /api/connectors/notion/search        {query} -> pages
POST   /api/connectors/notion/import        {page} -> a library document
POST   /api/connectors/notion/pages         {title, content} -> creates the page (the request is the approval)
POST   /api/connectors/notion/refresh/{id}  "Update from Notion": re-fetch an imported page, re-index if it changed
GET    /api/connectors/github/repos         repositories an issue can go to
POST   /api/connectors/{id}/tasks           {title, ...} -> a Linear issue, Jira task or GitHub issue (approval)
GET    /api/connectors/calendar/info        the calendar's name and time zone
POST   /api/connectors/calendar/events      {title, date, start?, minutes?} -> creates the event (the request is the approval)
"""

from __future__ import annotations

import os
import uuid
from urllib.parse import urlencode, urlsplit

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from config import UPLOAD_DIR, WEB_ORIGINS
from models.database import Document, get_db
from services import connectors, queue
from services.connectors import BY_ID, mcp_client, notion, oauth, store
from services.limits import check_and_count

router = APIRouter(prefix="/api/connectors", tags=["connectors"])

MAX_FILE_MB, MAX_LIBRARY_MB = 25, 100


def _available() -> bool:
    try:
        import mcp.client.streamable_http  # noqa: F401
    except ImportError:
        return False
    return store.configured() and connectors.features.enabled("connectors")


def _owner(x_client_id: str | None) -> str:
    if not x_client_id:
        raise HTTPException(400, "This browser has no DocuMind id yet; reload the app.")
    return x_client_id


def _connectable(cid: str):
    c = BY_ID.get(cid)
    if c is None:
        raise HTTPException(404, "No such connector.")
    if c.status != "connect":
        raise HTTPException(400, f"{c.name} can't be connected yet.")
    if not _available():
        raise HTTPException(503, "Connectors aren't set up on this server.")
    return c


def _state(owner: str | None, c) -> dict:
    out = {"connected": False}
    if owner and c.id == "telegram":
        from services import telegram

        out["connected"] = telegram.linked_count(owner) > 0
    if owner and c.status == "connect":
        link = store.get_link(owner, c.id)
        if link:
            out = {"connected": link.status == "connected", "expired": link.status == "expired", "label": link.label,
                   "connected_at": store.aware(link.created_at).isoformat() if link.created_at else None,
                   "last_used_at": store.aware(link.last_used_at).isoformat() if link.last_used_at else None}
        out["rules"] = connectors.rules(owner, c.id)
    return out


@router.get("")
@router.get("/")
def catalogue(x_client_id: str | None = Header(None)):
    from services import telegram

    ready = connectors.features.enabled("assistant_sign_in")
    shown = [c for c in connectors.CATALOG if (c.id != "telegram" or telegram.enabled())      # only where there is a bot
             and not (ready and c.id in connectors.SIGN_IN_APPS)]                             # then they're under "assistants"
    return {"available": _available(), "connectors": [{**connectors.describe(c), **_state(x_client_id, c)} for c in shown]}


class Connect(BaseModel):
    return_to: str = Field(max_length=500)


def _callback_url(request: Request, cid: str) -> str:
    base = os.getenv("CONNECTORS_CALLBACK_BASE", "").strip().rstrip("/")
    if not base and os.getenv("PUBLIC_HOSTNAME", "").strip():
        base = f"https://{os.environ['PUBLIC_HOSTNAME'].strip()}"
    if not base:
        base = str(request.base_url).rstrip("/")
    return f"{base}/api/connectors/{cid}/callback"


def _safe_return(url: str) -> str | None:
    p = urlsplit(url or "")
    origin = f"{p.scheme}://{p.netloc}"
    return url if p.scheme in ("http", "https") and origin in WEB_ORIGINS else None


@router.post("/{cid}/connect")
def connect(cid: str, body: Connect, request: Request, x_client_id: str | None = Header(None)):
    owner = _owner(x_client_id)
    c = _connectable(cid)
    back = _safe_return(body.return_to)
    if not back:
        raise HTTPException(400, "Connecting must start from the DocuMind web app.")
    try:
        url = oauth.start(c.id, owner, c.mcp_url, _callback_url(request, c.id), back)
    except oauth.OAuthError as e:
        raise HTTPException(502, str(e)) from e
    return {"url": url}


def _back(return_to: str, **params) -> RedirectResponse:
    sep = "&" if "?" in return_to else "?"
    return RedirectResponse(f"{return_to}{sep}{urlencode(params)}", status_code=303)


@router.get("/{cid}/callback")
def callback(cid: str, request: Request, code: str = "", state: str = "", error: str = ""):
    c = BY_ID.get(cid)
    if c is None or c.status != "connect":
        raise HTTPException(404, "No such connector.")
    if error or not code:
        taken = store.take_state(state, c.id) if state else None
        if taken:
            return _back(taken[1]["return_to"], connector=c.id, error="cancelled" if error == "access_denied" else "failed")
        return HTMLResponse("<p>The sign-in didn't finish. Close this tab and connect again from DocuMind.</p>", status_code=400)
    try:
        owner, tokens, back = oauth.finish(c.id, state, code, c.mcp_url)
    except oauth.OAuthError as e:
        return HTMLResponse(f"<p>{e} You can close this tab and connect again from DocuMind.</p>", status_code=400)
    if c.id == "calendar" and not tokens.get("workspace"):
        from services.connectors import calendar

        tokens["workspace"] = calendar.label_for(tokens["access_token"])
    if c.id == "github" and not tokens.get("workspace"):
        from services.connectors import github

        tokens["workspace"] = github.login_for(tokens["access_token"])
    store.save_link(owner, c.id, tokens, tokens.get("workspace"))
    store.log(owner, c.id, "connect", "ok", f"Connected {c.name}" + (f" ({tokens['workspace']})" if tokens.get("workspace") else ""))
    return _back(back, connector=c.id, connected="1")


@router.delete("/{cid}")
def disconnect(cid: str, x_client_id: str | None = Header(None)):
    owner = _owner(x_client_id)
    c = BY_ID.get(cid)
    if c is None:
        raise HTTPException(404, "No such connector.")
    if not store.delete_link(owner, c.id):
        raise HTTPException(404, f"{c.name} isn't connected.")
    store.log(owner, c.id, "disconnect", "ok", f"Disconnected {c.name}; its sign-in was deleted")
    return {"success": True}


class RuleIn(BaseModel):
    tool: str
    mode: str


@router.get("/{cid}/tools")
def list_tools(cid: str, x_client_id: str | None = Header(None)):
    """What DocuMind can do in a connected app, each tool with this owner's rule (discovered live for most apps)."""
    owner = _owner(x_client_id)
    c = _connectable(cid)
    if not c.discover:
        rules = connectors.rules(owner, cid)
        return {"tools": [{**connectors.describe(c)["tools"][i], "mode": rules[t.id]} for i, t in enumerate(c.tools)]}
    try:
        return {"tools": connectors.discovered(owner, cid)}
    except mcp_client.NotConnected as e:
        raise HTTPException(409, str(e)) from e
    except mcp_client.ConnectorError as e:
        raise HTTPException(502, str(e)) from e


@router.put("/{cid}/rules")
def set_rule(cid: str, body: RuleIn, x_client_id: str | None = Header(None)):
    owner = _owner(x_client_id)
    c = BY_ID.get(cid)
    if c is not None and c.discover:
        known = {t["id"]: t for t in connectors.discovered(owner, cid)} if store.get_link(owner, cid) else {}
        t = known.get(body.tool)
        if t is None:
            raise HTTPException(404, "No such tool.")
        if body.mode not in t["modes"]:
            raise HTTPException(400, "Tools that change something can be Ask first or Off.")
        store.set_rule(owner, cid, body.tool, body.mode)
        return {"rules": connectors.rules(owner, cid)}
    t = connectors.tool(cid, body.tool)
    if t is None:
        raise HTTPException(404, "No such tool.")
    if body.mode not in connectors.MODES[t.kind]:
        allowed = " or ".join({"on": "Allowed", "ask": "Ask first", "off": "Off"}[m] for m in connectors.MODES[t.kind])
        raise HTTPException(400, f"This tool can be {allowed}.")
    store.set_rule(owner, cid, t.id, body.mode)
    return {"rules": connectors.rules(owner, cid)}


@router.get("/{cid}/activity")
def activity(cid: str, x_client_id: str | None = Header(None)):
    return {"activity": store.activity(_owner(x_client_id), cid) if cid in BY_ID else []}


# ── Notion ─────────────────────────────────────────────

def _allowed(owner: str, tool_id: str) -> None:
    if connectors.mode(owner, "notion", tool_id) == "off":
        label = connectors.tool("notion", tool_id).label
        raise HTTPException(403, f"“{label}” is switched off in Connectors → Notion.")


def _run(owner: str, tool_id: str, fn, summary):
    try:
        out = fn()
    except mcp_client.NotConnected as e:
        store.log(owner, "notion", tool_id, "failed", str(e))
        raise HTTPException(409, str(e)) from e
    except mcp_client.ConnectorError as e:
        store.log(owner, "notion", tool_id, "failed", str(e))
        raise HTTPException(502, str(e)) from e
    store.log(owner, "notion", tool_id, "ok", summary(out))
    return out


@router.get("/notion/pages")
def notion_pages(x_client_id: str | None = Header(None)):
    """The pages DocuMind can see in this person's Notion (the list at the top of the Notion panel)."""
    owner = _owner(x_client_id)
    _connectable("notion")
    _allowed(owner, "search")
    try:
        found = notion.pages(owner, limit=25)
    except mcp_client.NotConnected as e:
        raise HTTPException(409, str(e)) from e
    except mcp_client.ConnectorError as e:
        raise HTTPException(502, str(e)) from e
    return {"pages": found}


class SearchIn(BaseModel):
    query: str = Field(max_length=300)


@router.post("/notion/search")
def notion_search(body: SearchIn, x_client_id: str | None = Header(None)):
    owner = _owner(x_client_id)
    _connectable("notion")
    _allowed(owner, "search")
    q = " ".join(body.query.split())
    if not q:
        raise HTTPException(400, "Type something to search for.")
    hits = _run(owner, "search", lambda: notion.search(owner, q, limit=10),
                lambda h: f"Searched for “{q[:60]}”: {len(h)} page{'s' if len(h) != 1 else ''}")
    return {"results": hits}


class ImportIn(BaseModel):
    page: str = Field(max_length=500)


@router.post("/notion/import")
def notion_import(body: ImportIn, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """A Notion page into the library: its text split at headings, stored and indexed like the extension's pages."""
    from services import url_import

    owner = _owner(x_client_id)
    _connectable("notion")
    _allowed(owner, "import")
    check_and_count("upload", owner, request.client.host if request.client else None)
    page = _run(owner, "import", lambda: notion.fetch(owner, body.page), lambda p: f"Imported “{p['title'][:80]}”")
    parts = notion.to_pages(page["text"])
    data = "\f".join(parts).encode("utf-8")
    if len(" ".join(parts).split()) < 20:
        raise HTTPException(400, "That Notion page has too little text to answer questions about.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"That page is larger than {MAX_FILE_MB} MB.")
    used = sum(d.file_size or 0 for d in db.query(Document).filter(Document.client_id == owner).all())
    if used + len(data) > MAX_LIBRARY_MB * 1024 * 1024:
        raise HTTPException(413, f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document to make room.")
    name = url_import.filename_for(page["title"] or "Notion page", "txt")
    doc_id = str(uuid.uuid4())
    path = os.path.join(UPLOAD_DIR, f"{doc_id}.txt")
    with open(path, "wb") as f:
        f.write(data)
    url = page["url"] if page.get("url") and page["url"].startswith("https://") else None
    db.add(Document(id=doc_id, filename=name, file_type="txt", file_size=len(data), status="processing", client_id=owner,
                    source_url=url, origin="notion"))
    db.commit()
    queue.enqueue("ingest", doc_id, client_id=owner, priority=queue.PRIORITY_UPLOAD, payload={"path": path, "ext": "txt"})
    return {"id": doc_id, "filename": name, "status": "processing", "source_url": url, "origin": "notion"}


@router.post("/notion/refresh/{doc_id}")
def notion_refresh(doc_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """"Update from Notion": fetch an imported page again and, when it changed, re-index the same document (its id,
    chats and links stay). Answers cached from the old text and views made from it (brief, actions) are dropped."""
    from services import artifacts
    from services.answer_cache import forget

    owner = _owner(x_client_id)
    _connectable("notion")
    _allowed(owner, "import")
    doc = db.query(Document).filter(Document.id == doc_id, Document.client_id == owner).first()
    if doc is None:
        raise HTTPException(404, "Document not found")
    if doc.origin != "notion" or not doc.source_url:
        raise HTTPException(400, "Only pages imported from Notion can be updated from Notion.")
    if doc.status == "processing":
        raise HTTPException(409, "This page is still being read. Try again in a moment.")
    page = _run(owner, "import", lambda: notion.fetch(owner, doc.source_url), lambda p: f"Checked “{p['title'][:80]}” for changes")
    parts = notion.to_pages(page["text"])
    data = "\f".join(parts).encode("utf-8")
    if len(" ".join(parts).split()) < 20:
        raise HTTPException(400, "That Notion page now has too little text to answer questions about.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"That page is larger than {MAX_FILE_MB} MB.")
    path = os.path.join(UPLOAD_DIR, f"{doc.id}.txt")
    try:
        with open(path, "rb") as f:
            if f.read() == data and doc.status == "indexed":
                return {"status": "unchanged", "id": doc.id}
    except FileNotFoundError:
        pass
    with open(path, "wb") as f:
        f.write(data)
    artifacts.delete_for_doc(db, doc.id)
    forget(doc.id)
    doc.status, doc.progress, doc.file_size = "processing", None, len(data)
    db.commit()
    queue.enqueue("ingest", doc.id, client_id=owner, priority=queue.PRIORITY_UPLOAD, payload={"path": path, "ext": "txt"})
    store.log(owner, "notion", "import", "ok", f"Updated “{page['title'][:80]}” from Notion")
    return {"status": "updating", "id": doc.id}


class PageIn(BaseModel):
    title: str = Field(max_length=200)
    content: str = Field(max_length=60_000)


@router.post("/notion/pages")
def notion_create(body: PageIn, x_client_id: str | None = Header(None)):
    """An act. It runs only from the person's Approve on the preview the web app shows (rule: Ask first)."""
    owner = _owner(x_client_id)
    _connectable("notion")
    _allowed(owner, "create")
    if not body.content.strip():
        raise HTTPException(400, "There's nothing to save.")
    made = _run(owner, "create", lambda: notion.create_page(owner, body.title, body.content),
                lambda p: f"Created the page “{p['title'][:80]}” after you approved it")
    return made



# ── Action items into work apps (Linear, Jira) ─────────

def _app_call(owner: str, cid: str, fn):
    try:
        return fn()
    except mcp_client.NotConnected as e:
        raise HTTPException(409, str(e)) from e
    except mcp_client.ConnectorError as e:
        raise HTTPException(502, str(e)) from e


@router.get("/linear/teams")
def linear_teams(x_client_id: str | None = Header(None)):
    from services.connectors import tasks

    owner = _owner(x_client_id)
    _connectable("linear")
    return {"teams": _app_call(owner, "linear", lambda: tasks.linear_teams(owner))}


@router.get("/github/repos")
def github_repos(x_client_id: str | None = Header(None)):
    from services.connectors import github

    owner = _owner(x_client_id)
    _connectable("github")
    return {"repos": _app_call(owner, "github", lambda: github.repos(owner))}


@router.get("/atlassian/sites")
def jira_sites(x_client_id: str | None = Header(None)):
    from services.connectors import tasks

    owner = _owner(x_client_id)
    _connectable("atlassian")
    return {"sites": _app_call(owner, "atlassian", lambda: tasks.jira_sites(owner))}


@router.get("/atlassian/projects")
def jira_projects(site: str, x_client_id: str | None = Header(None)):
    from services.connectors import tasks

    owner = _owner(x_client_id)
    _connectable("atlassian")
    return {"projects": _app_call(owner, "atlassian", lambda: tasks.jira_projects(owner, site))}


class TaskIn(BaseModel):
    title: str = Field(min_length=1, max_length=250)
    description: str = Field(default="", max_length=20_000)
    due: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    team: str | None = Field(default=None, max_length=100)        # Linear
    site: str | None = Field(default=None, max_length=200)        # Jira cloud id
    repo: str | None = Field(default=None, max_length=150)        # GitHub owner/name
    project: str | None = Field(default=None, max_length=50)      # Jira project key


@router.post("/{cid}/tasks")
def create_task(cid: str, body: TaskIn, x_client_id: str | None = Header(None)):
    """An act: a Linear issue or Jira task from an action item. It runs only from the person's Approve on the preview."""
    from services.connectors import tasks

    owner = _owner(x_client_id)
    if cid not in ("linear", "atlassian", "github"):
        raise HTTPException(404, "Tasks can go to Linear, Jira or GitHub.")
    c = _connectable(cid)
    tool = {"linear": tasks.LINEAR_CREATE, "atlassian": tasks.JIRA_CREATE, "github": "issue"}[cid]
    # GitHub's tools are DocuMind's own (with defaults); Linear's and Jira's are discovered (stored rules only)
    off = connectors.mode(owner, cid, tool) == "off" if cid == "github" else store.rules(owner, cid).get(tool) == "off"
    if off:
        raise HTTPException(403, f"Creating in {c.name} is switched off in Connectors → {c.name}.")
    if cid == "github":
        from services.connectors import github

        if not body.repo:
            raise HTTPException(400, "Choose a GitHub repository.")
        make = lambda: github.create_issue(owner, body.repo, body.title, body.description)  # noqa: E731
    elif cid == "linear":
        if not body.team:
            raise HTTPException(400, "Choose a Linear team.")
        make = lambda: tasks.linear_create(owner, body.title, body.description, body.team, body.due)  # noqa: E731
    else:
        if not (body.site and body.project):
            raise HTTPException(400, "Choose a Jira site and project.")
        make = lambda: tasks.jira_create(owner, body.title, body.description, body.site, body.project, body.due)  # noqa: E731
    try:
        made = make()
    except (mcp_client.NotConnected, mcp_client.ConnectorError) as e:
        store.log(owner, cid, tool, "failed", str(e))
        raise HTTPException(409 if isinstance(e, mcp_client.NotConnected) else 502, str(e)) from e
    store.log(owner, cid, tool, "ok", f"Created {made.get('key') or 'a task'}: “{body.title[:70]}” after you approved it")
    return made


# ── Google Calendar ────────────────────────────────────

@router.get("/calendar/info")
def calendar_info(x_client_id: str | None = Header(None)):
    from services.connectors import calendar

    owner = _owner(x_client_id)
    _connectable("calendar")
    return _app_call(owner, "calendar", lambda: calendar.info(owner))


class EventIn(BaseModel):
    title: str = Field(min_length=1, max_length=250)
    description: str = Field(default="", max_length=8000)
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    start: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")     # none: all day
    minutes: int = Field(default=30, ge=5, le=24 * 60)
    timezone: str | None = Field(default=None, max_length=64)


@router.post("/calendar/events")
def calendar_create(body: EventIn, x_client_id: str | None = Header(None)):
    """An act: an event from an action item. It runs only from the person's Approve on the preview the web app shows."""
    from services.connectors import calendar

    owner = _owner(x_client_id)
    _connectable("calendar")
    if connectors.mode(owner, "calendar", calendar.CREATE) == "off":
        raise HTTPException(403, "“Add events” is switched off in Connectors → Google Calendar.")
    try:
        made = calendar.create_event(owner, body.title, body.description, body.date, body.start, body.minutes, body.timezone)
    except (mcp_client.NotConnected, mcp_client.ConnectorError) as e:
        store.log(owner, "calendar", calendar.CREATE, "failed", str(e))
        raise HTTPException(409 if isinstance(e, mcp_client.NotConnected) else 502, str(e)) from e
    when = f"{body.date} {body.start}" if body.start else body.date
    store.log(owner, "calendar", calendar.CREATE, "ok", f"Added “{body.title[:70]}” on {when} after you approved it")
    return made
