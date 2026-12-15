"""
The Notion connector (pilot): search, read, import and create pages through Notion's hosted MCP server.

Notion's tool results are read defensively: structured JSON when the server sends it, else the text format it
uses for pages (`<page url="..."><properties>{...}</properties><content>...</content></page>`), else plain text.
Page text is untrusted like any upload: it is fenced and checked wherever it is used, and nothing in it can
trigger an act (acts run only from the person's click on a preview).
"""

from __future__ import annotations

import json
import re

from services.connectors import NOTION_URL, mcp_client

ID = "notion"
SEARCH, FETCH, CREATE = "notion-search", "notion-fetch", "notion-create-pages"
_URL = re.compile(r"https://(?:(?:www|app)\.)?notion\.(?:so|site|com)/[^\s\"'<>)\]]+")
_ID = re.compile(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}", re.I)
MAX_PAGE_CHARS = 400_000


def _text_arg(schema: dict, preferred=("query", "q", "search_query", "text", "keywords")) -> str:
    """The name of the search text argument in the live schema (Notion's docs don't name it)."""
    props = (schema or {}).get("properties") or {}
    for name in preferred:
        if name in props:
            return name
    for name in (schema or {}).get("required") or []:
        if (props.get(name) or {}).get("type") == "string":
            return name
    return "query"


def _results(data, text: str) -> list[dict]:
    """Search hits as [{id, title, url}] from JSON (any nesting) or from text."""
    found: list[dict] = []

    def walk(node):
        if isinstance(node, dict):
            if (node.get("id") or node.get("url")) and (node.get("title") is not None or node.get("url")):
                found.append(node)
                return
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    hits = []
    for n in found:
        url = n.get("url") if isinstance(n.get("url"), str) else ""
        pid = str(n.get("id") or (_ID.search(url).group(0) if url and _ID.search(url) else ""))
        title = n.get("title")
        title = title if isinstance(title, str) else (json.dumps(title)[:120] if title else "")
        if not (title or "").strip():                 # an untitled page: name it by how it starts
            hl = n.get("highlight") or n.get("text") or ""
            hl = " ".join(re.sub(r"<[^>]+>|[#*_`>]", " ", hl if isinstance(hl, str) else "").split())
            title = (hl[:60].rsplit(" ", 1)[0] + "…") if len(hl) > 60 else hl
        if pid or url:
            hits.append({"id": pid or url, "title": (title or "Untitled").strip()[:200], "url": url or None,
                         "edited": n.get("timestamp") or n.get("last_edited_time") or n.get("page_last_edited_at")})
    if not hits and text:
        for line in text.splitlines():
            m = _URL.search(line)
            if m:
                title = re.sub(r"[-*#>\[\]()`]|https?://\S+", " ", line).strip(" :|") or "Untitled"
                hits.append({"id": m.group(0), "title": " ".join(title.split())[:200], "url": m.group(0), "edited": None})
    seen, out = set(), []
    for h in hits:
        if h["id"] not in seen:
            seen.add(h["id"])
            out.append(h)
    return out


def search(owner: str, query: str, limit: int = 8) -> list[dict]:
    query = " ".join((query or "").split())[:300]
    if not query:
        return []
    res = mcp_client.call(owner, ID, NOTION_URL, SEARCH, lambda schema: {_text_arg(schema): query})
    if res["error"]:
        raise mcp_client.ConnectorError("Notion couldn't search right now. Try again in a minute.")
    return _results(res["data"], res["text"])[:limit]


def pages(owner: str, limit: int = 20) -> list[dict]:
    """The pages this person can open in Notion, most relevant first (Notion's search with no words)."""
    res = mcp_client.call(owner, ID, NOTION_URL, SEARCH,
                          lambda schema: {_text_arg(schema): "", **({"page_size": limit} if "page_size" in (schema.get("properties") or {}) else {})})
    if res["error"]:
        raise mcp_client.ConnectorError("Notion couldn't list your pages right now. Try again in a minute.")
    return _results(res["data"], res["text"])[:limit]


def _page(data, text: str, ref: str) -> dict:
    """A fetched page as {title, url, text}."""
    if isinstance(data, dict):
        title = data.get("title") or (data.get("properties") or {}).get("title")
        body = data.get("text") or data.get("content") or data.get("markdown") or ""
        url = data.get("url")
        if isinstance(body, str) and body.strip():
            if "<content>" in body:              # the hosted server wraps the page: keep only its content
                inner = _page(None, body, ref)
                body = inner["text"]
                title = title or inner["title"]
                url = url or inner["url"]
            return {"title": str(title or "Untitled")[:200], "url": url if isinstance(url, str) else None, "text": body}
    url = None
    m = re.search(r'<page[^>]*\burl="([^"]+)"', text or "")
    if m:
        url = m.group(1)
    title = None
    props = re.search(r"<properties>\s*(\{.*?\})\s*</properties>", text or "", re.S)
    if props:
        try:
            p = json.loads(props.group(1))
            title = p.get("title") or next((v for k, v in p.items() if "title" in k.lower() and isinstance(v, str)), None)
        except ValueError:
            pass
    content = re.search(r"<content>(.*?)</content>", text or "", re.S)
    body = content.group(1) if content else (text or "")
    if not title:
        heading = re.search(r"^#\s+(.+)$", body, re.M)
        title = heading.group(1).strip() if heading else None
    if not url:
        u = _URL.search(text or "") or (_URL.search(ref) if ref.startswith("http") else None)
        url = u.group(0) if u else None
    return {"title": (title or "Untitled")[:200], "url": url, "text": body.strip()[:MAX_PAGE_CHARS]}


def fetch(owner: str, page: str) -> dict:
    page = (page or "").strip()
    if not page or len(page) > 500:
        raise mcp_client.ConnectorError("That isn't a Notion page.")
    res = mcp_client.call(owner, ID, NOTION_URL, FETCH, {"id": page})
    if res["error"]:
        raise mcp_client.ConnectorError("Notion couldn't open that page. It may not be shared with DocuMind.")
    got = _page(res["data"], res["text"], page)
    if not got["text"]:
        raise mcp_client.ConnectorError("That Notion page is empty.")
    return got


def create_page(owner: str, title: str, markdown: str) -> dict:
    """A new private page with this title and content; returns {url}."""
    title = " ".join((title or "").split())[:200] or "From DocuMind"
    res = mcp_client.call(owner, ID, NOTION_URL, CREATE,
                          {"pages": [{"properties": {"title": title}, "content": markdown[:60_000]}]})
    if res["error"]:
        raise mcp_client.ConnectorError("Notion didn't create the page. " + (res["text"][:200] if res["text"] else "Try again."))
    url = None
    if isinstance(res["data"], dict):
        pages = res["data"].get("pages") or []
        if pages and isinstance(pages[0], dict):
            url = pages[0].get("url")
    if not url:
        m = _URL.search(res["text"] or "")
        url = m.group(0) if m else None
    return {"url": url, "title": title}


def to_pages(text: str, limit_chars: int = 6000) -> list[str]:
    """Split a page's markdown into parts at headings (like the extension does), for import-text."""
    parts, cur = [], []
    size = 0
    for line in text.splitlines():
        if re.match(r"^#{1,3}\s", line) and size > 400:
            parts.append("\n".join(cur).strip())
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
        if size > limit_chars:
            parts.append("\n".join(cur).strip())
            cur, size = [], 0
    if cur:
        parts.append("\n".join(cur).strip())
    return [p for p in parts if p]


def ready(owner: str | None) -> bool:
    """Whether the assistant may look in this owner's Notion: connected, and both read tools Allowed."""
    from services import connectors
    from services.connectors import store

    if not owner or not store.configured():
        return False
    link = store.get_link(owner, ID)
    if link is None or link.status != "connected":
        return False
    rules = connectors.rules(owner, ID)
    return rules.get("search") == "on" and rules.get("read") == "on"


def lookup(owner: str, question: str, search_text: str, doc_chunks: list[dict], *, partial: bool, extra_rules: str = "",
           doc_answer: str = "", pages_to_read: int = 2) -> dict:
    """
    The assistant's Notion step, shaped like web_lookup.lookup: search, read the best pages, and answer only from
    passages it cites ([Wn] markers, verified sentence by sentence by the same code as the web step).
    """
    from services import web_lookup
    from services.connectors import store

    query = search_text or question
    try:
        hits = search(owner, query, limit=5)
        pages = []
        for h in hits[:pages_to_read]:
            p = fetch(owner, h["id"])
            pages.append(web_lookup.WebPage(title=p["title"] or h["title"], url=p["url"] or h.get("url") or "",
                                            site="Notion", text=p["text"][:20_000], provider="notion"))
    except mcp_client.ConnectorError as e:
        store.log(owner, ID, "read", "failed", f"Couldn't look in Notion: {e}", actor="assistant")
        return {"status": "unavailable", "sources": [], "providers": ["notion"], "text": "", "origin": "notion"}
    if not pages:
        store.log(owner, ID, "search", "ok", f"Looked for “{query[:60]}”: nothing relevant", actor="assistant")
        return {"status": "nothing_found", "sources": [], "providers": ["notion"], "text": "", "origin": "notion"}
    web = web_lookup.passages(query, pages)
    out = web_lookup.answer(question, web, doc_chunks, partial=partial, extra_rules=extra_rules, doc_answer=doc_answer)
    sources = [{"n": i + 1, "title": p["title"], "url": p["url"], "site": "Notion", "provider": "notion",
                "text": p["chunk"][:300], "cited": (i + 1) in out.get("used", [])} for i, p in enumerate(web)]
    store.log(owner, ID, "read", "ok",
              f"Answered from {len(pages)} page{'s' if len(pages) != 1 else ''} for “{query[:60]}”" if out["status"] == "answered"
              else f"Read {len(pages)} page{'s' if len(pages) != 1 else ''} for “{query[:60]}”; they didn't answer it", actor="assistant")
    return {"status": out["status"], "sources": sources, "providers": ["notion"], "text": out.get("text", ""),
            "query": query, "origin": "notion", "dropped_unsupported": out.get("dropped_unsupported", 0)}
