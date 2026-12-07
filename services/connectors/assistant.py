"""
Questions about the connections themselves ("is my Notion connected?", "which Notion pages can you see?") are
answered directly from the real connection state, not by searching documents for them.

Questions about what a page *says* are left to the normal answer path (the document, then Notion, then the web).
"""

from __future__ import annotations

import re

_APP = re.compile(r"\bnotion\b|\bconnectors?\b|\bconnected apps?\b", re.I)
_STATUS = re.compile(r"\b(connect(ed|ion)?|link(ed)?|access|can you (see|read|open)|which|what pages|list|show( me)?|how many|available|set ?up)\b", re.I)
_CONTENT = re.compile(r"\b(about|say|says|said|mention|explain|summari[sz]e|according|written|describe|tell me what)\b", re.I)


def is_status_question(question: str) -> bool:
    q = question.strip()
    return len(q) <= 160 and bool(_APP.search(q)) and bool(_STATUS.search(q)) and not _CONTENT.search(q)


def status_reply(owner: str | None, question: str) -> str | None:
    """A direct answer about the Notion connection, or None when the question isn't about it."""
    if not is_status_question(question):
        return None
    from services import connectors
    from services.connectors import mcp_client, notion, store

    link = store.get_link(owner, "notion") if owner and store.configured() else None
    if link is None:
        return ("Notion isn't connected yet. Open **Connectors** in the sidebar, choose **Notion** and click "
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
