"""
distill.py — DocuMind's side of Distill (https://github.com/cs-gitrp/distill), the gateway that records model calls so
DocuMind can train its own smaller models. Off unless DISTILL_BASE_URL and DISTILL_API_KEY are set and "distill" is
listed in LLM_PROVIDERS; without them nothing here does anything.

This module keeps the promises of the privacy page (section "Training DocuMind's own models"):

  * What may be kept. Every call says so itself (X-Distill-Capture). Text is offered only for a chat over one document,
    with the person, conversation and document it belongs to, so it can be found again. Everything else sends counts and
    timings only. Private mode never calls a model from the server, so it never gets here.
  * Google. Nothing read through Google's APIs may train a model: a document from Drive, or a chat where a connected app
    could answer or has answered, is never offered.
  * Deleting. A deleted document, conversation or account is written down in the same transaction and sent to Distill
    until it confirms, across restarts. Records made before someone signed in are filed under their browser's code, so
    that code is remembered when its library moves into the account.

To stop recording, take "distill" out of LLM_PROVIDERS and leave the two keys for 90 days: until then Distill may still
hold records, and deletions have to reach it.

Distill removes names, numbers and other personal details before it stores any text.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import re
import threading

import httpx
from sqlalchemy import Column, DateTime, Integer, String
from sqlalchemy.orm import Session

from models.database import Base, SessionLocal

logger = logging.getLogger(__name__)

GOOGLE_LINK = re.compile(r"^https?://([\w-]+\.)*google(usercontent)?\.com/", re.I)
TIMEOUT_S = 10.0
KEPT = dt.timedelta(days=90)                    # Distill keeps no record longer, so an earlier code is useless after that


class DistillForget(Base):
    """A deletion Distill hasn't confirmed yet."""
    __tablename__ = "distill_forget"
    id = Column(Integer, primary_key=True, autoincrement=True)
    kind = Column(String, nullable=False)          # user | conversation | source
    value = Column(String, nullable=False)
    created_at = Column(DateTime, nullable=False, default=lambda: dt.datetime.now(dt.timezone.utc))


class DistillEarlier(Base):
    """A code this person's records were filed under before their library moved here (signing in, pairing)."""
    __tablename__ = "distill_earlier"
    owner = Column(String, primary_key=True)
    code = Column(String, primary_key=True)
    created_at = Column(DateTime, nullable=False, default=lambda: dt.datetime.now(dt.timezone.utc))


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def configured() -> bool:
    return bool(_env("DISTILL_BASE_URL") and _env("DISTILL_API_KEY"))


# ── what each call may be used for ──

def links(db: Session, owner: str | None, session_id: str, document) -> dict[str, str]:
    """Headers that let a chat's calls be kept as text, or {} when they must not be."""
    from services import tracing

    if not configured() or not owner or not session_id or document is None:
        return {}
    try:
        if from_google(document) or _apps_involved(db, owner, session_id):
            return {}
    except Exception as e:  # noqa: BLE001 — in doubt, don't offer it
        logger.warning("distill: could not check what a chat uses: %s", type(e).__name__)
        return {}
    return {
        "X-Distill-Capture": "content",
        "X-Distill-User": tracing.anonymous_user(owner) or "",
        "X-Distill-Conversation": session_id,
        "X-Distill-Sources": document.id,
    }


def from_google(document) -> bool:
    return bool(GOOGLE_LINK.match(document.source_url or ""))


def _apps_involved(db: Session, owner: str, session_id: str) -> bool:
    """A connected app can answer in this chat, or did earlier (its words are then in the conversation so far)."""
    from models.database import Message
    from services.connectors import apps_search

    if apps_search.ready_apps(owner):
        return True
    return db.query(Message.id).filter(
        Message.session_id == session_id,
        Message.content.contains("**From your connected apps**") | Message.content.contains("**From your Notion**"),
    ).first() is not None


def headers(role: str) -> dict[str, str]:
    """For one model call: which step of which run it is, and what may be kept."""
    from services import tracing

    trace = tracing.current()
    out = {"X-Distill-Task": role, "X-Distill-Capture": "metadata"}
    if trace is not None:
        out |= {"X-Distill-Run": trace.run_id, **trace.distill}
    return out


# ── deletions ──

def forget(db: Session, kind: str, values: list[str]) -> None:
    """Write deletions down in the caller's transaction; `flush` sends them once it's committed."""
    if configured():
        db.add_all([DistillForget(kind=kind, value=v) for v in values if v])


def moved(db: Session, old: str, new: str) -> None:
    """A library changes owner, in the caller's transaction: its records stay under the old owner's codes."""
    from services import tracing

    if not configured():
        return
    now = dt.datetime.now(dt.timezone.utc)
    db.query(DistillEarlier).filter(DistillEarlier.created_at < now - KEPT).delete(synchronize_session=False)
    earlier = db.query(DistillEarlier).filter(DistillEarlier.owner == old)
    codes = {tracing.anonymous_user(old), *(row.code for row in earlier)} - {tracing.anonymous_user(new)}
    earlier.delete(synchronize_session=False)
    for code in codes:
        db.merge(DistillEarlier(owner=new, code=code, created_at=now))


def forget_person(db: Session, owner: str | None) -> None:
    """Everything filed under this person, also from before they signed in, in the caller's transaction."""
    from services import tracing

    if not configured() or not owner:
        return
    earlier = db.query(DistillEarlier).filter(DistillEarlier.owner == owner)
    forget(db, "user", [tracing.anonymous_user(owner) or "", *(row.code for row in earlier)])
    earlier.delete(synchronize_session=False)


_flushing = threading.Lock()


def flush() -> int:
    """Send every waiting deletion. One that isn't confirmed stays and is sent again later. Returns how many went."""
    if not configured() or not _flushing.acquire(blocking=False):
        return 0
    sent = 0
    try:
        with SessionLocal() as db, httpx.Client(timeout=TIMEOUT_S) as client:
            for row in db.query(DistillForget).order_by(DistillForget.id).limit(500).all():
                r = client.post(f"{_env('DISTILL_BASE_URL').rstrip('/')}/forget", json={"kind": row.kind, "id": row.value},
                                headers={"Authorization": f"Bearer {_env('DISTILL_API_KEY')}"})
                if r.status_code != 200:
                    logger.warning("distill: a deletion was not confirmed (%d); trying again later", r.status_code)
                    if r.status_code == 400:
                        continue          # this one is refused; the others can still go
                    break
                db.delete(row)
                db.commit()
                sent += 1
    except Exception as e:  # noqa: BLE001 — the deletion stays written down
        logger.warning("distill: deletions not sent (%s); trying again later", type(e).__name__)
    finally:
        _flushing.release()
    return sent


def flush_soon() -> None:
    """Send without making the person who pressed Delete wait."""
    if configured():
        threading.Thread(target=flush, name="distill-forget", daemon=True).start()
