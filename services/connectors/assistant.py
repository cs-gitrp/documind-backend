"""
Questions about the connections themselves ("is my Notion connected?", "is calendar connected?", "which apps are
connected?") are answered directly from the real connection state, not by searching documents for them.

Questions about what a page *says* are left to the normal answer path (the document, then the apps, then the web).
"""

from __future__ import annotations

import re

# each connectable app and the words people use for it (misspellings included)
NAMES = {
    "notion": ("Notion", re.compile(r"\bnotion\b", re.I)),
    "linear": ("Linear", re.compile(r"\blinear\b", re.I)),
    "atlassian": ("Jira and Confluence", re.compile(r"\b(jira|confluence|atlassian)\b", re.I)),
    "github": ("GitHub", re.compile(r"\bgit ?hub\b", re.I)),
    "calendar": ("Google Calendar", re.compile(r"\bcalend[ae]rs?\b|\bg ?cal\b", re.I)),
}
# what each link lets DocuMind do: (rule for reading while answering, what that means, rule for acting, what that means)
DOES = {
    "linear": ("list_issues", "When your documents don't answer, I search your Linear issues and cite them.",
               "save_issue", "I can turn action items into Linear issues after you approve each one (Actions → Send)."),
    "atlassian": ("searchJiraIssuesUsingJql", "When your documents don't answer, I search your Jira issues and cite them.",
                  "createJiraIssue", "I can turn action items into Jira tasks after you approve each one (Actions → Send)."),
    "github": ("search", "When your documents don't answer, I search your repositories' issues, pull requests and docs and cite them.",
               "issue", "I can open GitHub issues from action items and answers after you approve each one."),
    "calendar": ("events", "When your documents don't answer, I look in your calendar and cite the event.",
                 "create", "I can add deadlines and meetings from action items as events after you approve each one (Actions → Send)."),
}
_APP = re.compile("|".join(rx.pattern for _, rx in NAMES.values()) + r"|\bconnectors?\b|\bconnected apps?\b|\bapps\b.*\bconnected\b|\bmy (apps?|connections)\b", re.I)
_STATUS = re.compile(r"\b(connect(ed|ions?)?|link(ed)?|access|can you (see|read|open)|which|what pages|list|show( me)?|how many|available|set ?up)\b", re.I)
_CONTENT = re.compile(r"\b(about|say|says|said|mention|explain|summari[sz]e|according|written|describe|tell me what)\b", re.I)


def is_status_question(question: str) -> bool:
    q = question.strip()
    return len(q) <= 160 and bool(_APP.search(q)) and bool(_STATUS.search(q)) and not _CONTENT.search(q)


def status_reply(owner: str | None, question: str) -> str | None:
    """A direct answer about the connections the question names (all of them when it names none), or None when the
    question isn't about a connection."""
    if not is_status_question(question):
        return None
    named = [cid for cid, (_, rx) in NAMES.items() if rx.search(question)]
    if named == ["notion"]:
        return _notion_reply(owner)
    return "\n\n".join(_app_line(owner, cid) for cid in (named or list(NAMES)))


def _app_line(owner: str | None, cid: str) -> str:
    from services import connectors
    from services.connectors import store

    name = NAMES[cid][0]
    link = store.get_link(owner, cid) if owner and store.configured() else None
    if link is None:
        return f"**{name}** isn't connected yet. Open **Connectors** (under **More**), choose **{name}** and click **Connect**."
    if link.status != "connected":
        return f"Your **{name}** connection has expired. Open **Connectors → {name}** and click **Reconnect**."
    who = f" ({link.label})" if link.label else ""
    if cid == "notion":
        return f"Yes, **Notion**{who} is connected. Ask “which Notion pages can you see?” to list them."
    rules = connectors.rules(owner, cid) if not connectors.BY_ID[cid].discover else store.rules(owner, cid)
    read_rule, reads, act_rule, acts = DOES[cid]
    lines = [f"Yes, **{name}**{who} is connected."]
    lines.append(reads if rules.get(read_rule) != "off" else f"Reading {name} while answering is switched off.")
    lines.append(acts if rules.get(act_rule) != "off" else f"Creating things in {name} is switched off.")
    return " ".join(lines)


def _notion_reply(owner: str | None) -> str:
    from services import connectors
    from services.connectors import mcp_client, notion, store

    link = store.get_link(owner, "notion") if owner and store.configured() else None
    if link is None:
        return ("Notion isn't connected yet. Open **Connectors** (under **More**), choose **Notion** and click "
                "**Connect Notion**. After that I can answer from your pages, import them, and save answers there.")
    if link.status != "connected":
        return "Your Notion connection has expired. Open **Connectors → Notion** and click **Reconnect**."
    rules = connectors.rules(owner, "notion")
    where = f" (**{link.label}**)" if link.label else ""
    lines = [f"Yes, your Notion{where} is connected."]
    if rules.get("search") == "off":
        lines.append("Searching Notion is switched off in **Connectors → Notion**, so I can't list your pages.")
        return " ".join(lines)
    try:
        pages = notion.pages(owner, limit=8)
    except mcp_client.ConnectorError:
        pages = None
    if pages is None:
        lines.append("I couldn't reach Notion just now to list your pages; try again in a minute.")
    elif not pages:
        lines.append("I don't see any pages in it yet.")
    else:
        lines.append(f"I can see these pages{' (most recent first)' if len(pages) > 1 else ''}:\n")
        lines.append("\n".join(f"- {p['title']}" for p in pages))
    reads = rules.get("read") == "on"
    lines.append("\n" + ("When this document doesn't answer a question, I look in your Notion and cite the page. "
                         if reads else "Reading Notion while answering is switched off. ")
                 + "To chat about one page directly, open **Connectors → Notion** and click **Ask** next to it.")
    return "\n".join(lines) if pages else " ".join(lines)
