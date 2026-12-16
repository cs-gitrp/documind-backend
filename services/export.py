"""
D3 export and share: a conversation as a self-contained, cited document (PRD §5.4, TRD §6 D3).

The same function feeds the Markdown download and the public share view, and both pass every answer
through the output guard again: a shared page must never revive a link or image the chat had removed.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from models.database import ChatSession, Document, Message, utc_iso
from services.injection import guard_output

_MARKER = re.compile(r"⟦[^⟧]*⟧")


def conversation(db: Session, session: ChatSession) -> dict:
    """{title, document, created_at, messages: [{role, content, sources, created_at}]}, guarded."""
    doc = db.query(Document).filter(Document.id == session.document_id).first()
    rows = db.query(Message).filter(Message.session_id == session.id).order_by(Message.created_at).all()
    messages = []
    for m in rows:
        sources = json.loads(m.sources) if m.sources else []
        content = _MARKER.sub("", m.content).strip()
        if m.role == "assistant":
            content = guard_output(content, [{"chunk": s.get("text", "")} for s in sources])["text"]
        messages.append({
            "role": m.role, "content": content, "mode": m.mode,
            "sources": [{"page": s.get("page"), "chunk_id": s.get("chunk_id"), "text": s.get("text", ""),
                         "rerank_score": s.get("rerank_score")} for s in sources],
            "created_at": utc_iso(m.created_at),
            # Visuals 2: a diagram travels whole; a page or picture as its card (the share view asks for it by link)
            **({"visual": _visual(m.visual)} if m.visual and _visual(m.visual) else {}),
        })
    return {
        "title": session.title or "Conversation",
        "document": {"id": doc.id, "filename": doc.filename, "file_type": doc.file_type, "pages": doc.page_count} if doc else None,
        "created_at": utc_iso(session.created_at),
        "messages": messages,
    }


def _visual(raw: str) -> dict | None:
    try:
        v = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return v if isinstance(v, dict) and v.get("kind") else None


def shared_artifact_ids(db: Session, session_id: str) -> set[str]:
    """The generated pages and pictures a conversation contains: the only artifacts its share link may open."""
    ids = set()
    for (raw,) in db.query(Message.visual).filter(Message.session_id == session_id, Message.visual.isnot(None)).all():
        v = _visual(raw) or {}
        if v.get("kind") in ("page", "image") and v.get("artifact_id"):
            ids.add(v["artifact_id"])
    return ids


def to_markdown(conv: dict) -> str:
    doc = conv["document"]["filename"] if conv["document"] else "a deleted document"
    lines = [f"# {conv['title']}", "",
             f"Questions about **{doc}**, answered by DocuMind. Every numbered citation refers to the sources listed under each answer.",
             f"Exported {datetime.now(timezone.utc).strftime('%d %b %Y, %H:%M UTC')}.", ""]
    for m in conv["messages"]:
        if m["role"] == "user":
            lines += ["---", "", "## " + " ".join(m["content"].split()), ""]
            continue
        lines += [m["content"], ""]
        if m["sources"]:
            lines += ["**Sources**", ""]
            for i, s in enumerate(m["sources"], 1):
                snippet = " ".join((s["text"] or "").split())
                lines.append(f"{i}. Page {s['page']}: “{snippet}{'…' if len(snippet) >= 295 else ''}”")
            lines.append("")
    lines += ["---", "", "_Generated with DocuMind. Answers come only from the document; check the cited passages._", ""]
    return "\n".join(lines)
