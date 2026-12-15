"""
Connected apps as sources in a chat (step 3 of the new chat screen): when the documents don't answer, or the question
names an app, DocuMind searches every connected app it may read, and answers only from what it cites.

  * Notion: notion-search (understands whole questions), then the best pages in full.
  * Linear: list_issues and list_documents with the question's key words.
  * Jira: searchJiraIssuesUsingJql with `text ~ "<key words>"` on each site; Confluence with CQL where the site has it
    (Atlassian's general `search` needs their Rovo app, which most sites don't have).
  * Google Calendar: events on the main calendar matching the key words, six months back to a year ahead.
  * GitHub: issues and pull requests the person takes part in, then Markdown docs in their own repositories.
Each app is asked only while connected and while the read tool it needs isn't switched off; one app failing never
stops the others. Results become passages, and the answer step is the web step's (every sentence cites a passage
and is checked against it). App text is untrusted like any upload, and nothing here can create or change anything.
"""

from __future__ import annotations

import logging
import re

from services.connectors import BY_ID, mcp_client, store

logger = logging.getLogger(__name__)

_STOP = set("""a an the of to in on for and or but is are was were be been being do does did what which who whom whose when
where why how can could should would will shall may might must my your our their his her its this that these those it i
me we you they them about from with by at as into than then there here have has had not no any all some more most
tell show give find list get please much many
notion linear jira confluence ticket tickets issue issues page pages doc docs document documents wiki talks says
calendar calender schedule scheduled meeting meetings event events
github repo repos repository pull request requests""".split())
_APPS = re.compile(r"\b(notion|linear|jira|confluence|ticket|tickets|issue|issues|wiki|github|repos?|repository|pull requests?|prs?|calend[ae]rs?|meetings?|events?|schedule[ds]?)\b", re.I)
LINEAR_READ, JIRA_READ, CALENDAR_READ = "list_issues", "searchJiraIssuesUsingJql", "events"


def keywords(text: str, n: int = 5) -> str:
    """The question's key words for keyword searches (Linear, Jira): stop words out, longest words first."""
    words = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9-]{2,}", text) if w.lower() not in _STOP]
    seen, out = set(), []
    for w in sorted(words, key=len, reverse=True):
        if w.lower() not in seen:
            seen.add(w.lower())
            out.append(w)
    return " ".join(out[:n])


def tries(words: str) -> list[str]:
    """Keyword searches to try, strongest first: all key words, then the two longest, then the longest."""
    w = words.split()
    out = [" ".join(w), " ".join(w[:2]), w[0]] if w else []
    return list(dict.fromkeys(x for x in out if x))


def mentions_app(question: str) -> bool:
    return bool(_APPS.search(question))


def ready_apps(owner: str | None) -> list[str]:
    """Connected apps this owner lets DocuMind read while answering."""
    from services.connectors import notion

    if not owner or not store.configured():
        return []
    out = ["notion"] if notion.ready(owner) else []
    for cid, tool in (("linear", LINEAR_READ), ("atlassian", JIRA_READ), ("calendar", CALENDAR_READ), ("github", "search")):
        link = store.get_link(owner, cid)
        if link and link.status == "connected" and store.rules(owner, cid).get(tool) != "off":
            out.append(cid)
    return out


def _text(v) -> str:
    """Plain text from a string or an Atlassian document (ADF) node."""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return (v.get("text") or "") + " ".join(_text(c) for c in v.get("content") or [])
    if isinstance(v, list):
        return " ".join(_text(x) for x in v)
    return ""


def _clean(s: str) -> str:
    return " ".join(re.sub(r"<linear-image>.*?</linear-image>|<[^>]+>", " ", s or "").split())


def _notion(owner: str, question: str, pages_to_read: int = 2):
    from services import web_lookup
    from services.connectors import notion

    out = []
    for h in notion.search(owner, question, limit=5)[:pages_to_read]:
        p = notion.fetch(owner, h["id"])
        out.append(web_lookup.WebPage(title=p["title"] or h["title"], url=p["url"] or h.get("url") or "", site="Notion",
                                      text=p["text"][:20_000], provider="notion"))
    return out


def _linear(owner: str, words: str):
    from services import web_lookup

    url = BY_ID["linear"].mcp_url
    out = []
    issues: list = []
    for q in tries(words):
        res = mcp_client.call(owner, "linear", url, LINEAR_READ, {"query": q, "limit": 5})
        issues = (res["data"] or {}).get("issues") or [] if isinstance(res["data"], dict) else []
        if issues:
            break
    for i in issues:
        if not isinstance(i, dict):
            continue
        body = _clean(i.get("description") or "")
        state = i.get("status") or i.get("state") or ""
        state = state.get("name", "") if isinstance(state, dict) else state
        text = f"{i.get('title', '')}. {('Status: ' + state + '. ') if state else ''}{body}".strip()
        if len(text.split()) >= 5:
            out.append(web_lookup.WebPage(title=f"{i.get('id', '')} {i.get('title', '')}".strip(), url=i.get("url") or "",
                                          site="Linear", text=text, provider="linear"))
    try:
        docs = mcp_client.call(owner, "linear", url, "list_documents", {"query": words, "limit": 3})
        for d in ((docs["data"] or {}).get("documents") or [] if isinstance(docs["data"], dict) else []):
            if not isinstance(d, dict):
                continue
            body = _clean(d.get("content") or d.get("summary") or "")
            if len(body.split()) >= 10:
                out.append(web_lookup.WebPage(title=d.get("title", "Linear document"), url=d.get("url") or "", site="Linear",
                                              text=body[:20_000], provider="linear"))
    except mcp_client.ConnectorError:
        pass                                               # documents are extra; issues are the main thing
    return out


def _atlassian(owner: str, words: str):
    from services import web_lookup
    from services.connectors import tasks

    url = BY_ID["atlassian"].mcp_url
    out = []
    terms = re.sub(r'["\\]', " ", words).strip()
    for site in tasks.jira_sites(owner)[:2]:
        found: list = []
        for q in tries(terms):
            res = mcp_client.call(owner, "atlassian", url, JIRA_READ,
                                  {"cloudId": site["id"], "jql": f'text ~ "{q}" ORDER BY updated DESC', "maxResults": 5,
                                   "fields": ["summary", "description", "status"], "responseContentFormat": "markdown"})
            found = (res["data"] if isinstance(res["data"], dict) else {}).get("issues") or []
            if found:
                break
        for i in found:
            f = i.get("fields") or {}
            status = (f.get("status") or {}).get("name", "") if isinstance(f.get("status"), dict) else ""
            text = f"{f.get('summary', '')}. {('Status: ' + status + '. ') if status else ''}{_clean(_text(f.get('description')))}".strip()
            if i.get("key") and len(text.split()) >= 4:
                out.append(web_lookup.WebPage(title=f"{i['key']} {f.get('summary', '')}".strip(),
                                              url=f"{site['url']}/browse/{i['key']}" if site.get("url") else "",
                                              site="Jira", text=text, provider="jira"))
        try:                                               # Confluence, where the site has it
            c = mcp_client.call(owner, "atlassian", url, "searchConfluenceUsingCql",
                                {"cloudId": site["id"], "cql": f'text ~ "{terms}"', "limit": 3})
            if not c["error"] and isinstance(c["data"], dict):
                for r in c["data"].get("results") or []:
                    body = _clean(r.get("excerpt") or "")
                    title = (r.get("content") or {}).get("title") or r.get("title") or "Confluence page"
                    if len(body.split()) >= 8:
                        link = (r.get("content") or {}).get("_links", {}).get("webui") or r.get("url") or ""
                        out.append(web_lookup.WebPage(title=title, url=f"{site['url']}/wiki{link}" if link.startswith("/") else link,
                                                      site="Confluence", text=body, provider="confluence"))
        except mcp_client.ConnectorError:
            pass
    return out


def _calendar(owner: str, words: str):
    from services import web_lookup
    from services.connectors import calendar

    found: list = []
    for q in tries(words):
        found = calendar.search(owner, q)
        if found:
            break
    return [web_lookup.WebPage(title=e["title"], url=e["url"], site="Google Calendar", text=e["text"], provider="calendar")
            for e in found if len(e["text"].split()) >= 4]


def _github(owner: str, words: str):
    from services import connectors, web_lookup
    from services.connectors import github

    found: list = []
    for q in tries(words):
        found = github.search(owner, q)
        if found:
            break
    if connectors.mode(owner, "github", github.DOCS) != "off":
        try:
            found += github.docs(owner, words)
        except mcp_client.ConnectorError:
            pass                                           # docs are extra; issues are the main thing
    return [web_lookup.WebPage(title=e["title"], url=e["url"], site="GitHub", text=e["text"], provider="github")
            for e in found if len(e["text"].split()) >= 4]


def lookup(owner: str, question: str, search_text: str, doc_chunks: list[dict], *, partial: bool, extra_rules: str = "",
           doc_answer: str = "") -> dict:
    """The connected-apps step, shaped like web_lookup.lookup (status, sources, providers, text, origin)."""
    from services import web_lookup

    apps = ready_apps(owner)
    query = search_text or question
    words = keywords(query) or query
    pages, asked = [], []
    for app, fn in (("notion", lambda: _notion(owner, query)), ("linear", lambda: _linear(owner, words)),
                    ("atlassian", lambda: _atlassian(owner, words)), ("calendar", lambda: _calendar(owner, words)),
                    ("github", lambda: _github(owner, words))):
        if app not in apps:
            continue
        try:
            found = fn()
            asked.append(app)
            pages += found
            store.log(owner, app, "read", "ok", f"Looked for “{words[:60]}” while answering: {len(found)} found", actor="assistant")
        except (mcp_client.NotConnected, mcp_client.ConnectorError) as e:
            store.log(owner, app, "read", "failed", f"Couldn’t search while answering: {e}", actor="assistant")
        except Exception:  # noqa: BLE001 — one app's odd answer mustn't stop the rest
            logger.exception("app search failed for %s", app)
    providers = sorted({p.provider for p in pages}) or asked
    origin = "notion" if providers == ["notion"] else "apps"
    if not pages:
        return {"status": "nothing_found" if asked else "unavailable", "sources": [], "providers": providers, "text": "", "origin": origin}
    web = web_lookup.passages(query, pages)
    out = web_lookup.answer(question, web, doc_chunks, partial=partial, extra_rules=extra_rules, doc_answer=doc_answer)
    sources = [{"n": i + 1, "title": p["title"], "url": p["url"], "site": p["site"], "provider": p["provider"],
                "text": p["chunk"][:300], "cited": (i + 1) in out.get("used", [])} for i, p in enumerate(web)]
    return {"status": out["status"], "sources": sources, "providers": providers, "text": out.get("text", ""),
            "query": query, "origin": origin, "dropped_unsupported": out.get("dropped_unsupported", 0)}
