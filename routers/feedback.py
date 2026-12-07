"""
R1 feedback: thumbs up/down on answers, and the Quality page's numbers (PRD §5.5, TRD §6 R1).

POST   /api/feedback                {message_id, rating: 1 | -1, reason?, comment?}  one vote per client per answer
DELETE /api/feedback/{message_id}   take the vote back
GET    /api/quality?days=30         public aggregates (no user content) + the caller's own recent thumbs-down
"""

from __future__ import annotations

import datetime
import logging
from collections import Counter, defaultdict
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models.database import ChatSession, Feedback, Message, get_db
from services import features, tracing

logger = logging.getLogger(__name__)
router = APIRouter(tags=["feedback"])
features.register("feedback", default=True)

REASONS = ("wrong", "not_cited", "incomplete", "other")


class FeedbackIn(BaseModel):
    message_id: str
    rating: Literal[1, -1]
    reason: Literal["wrong", "not_cited", "incomplete", "other"] | None = None
    comment: str | None = Field(default=None, max_length=500)


def _owned_answer(db: Session, message_id: str, client_id: str | None) -> Message:
    if not client_id:
        raise HTTPException(400, "Missing client id")
    msg = db.query(Message).filter(Message.id == message_id, Message.role == "assistant").first()
    if not msg:
        raise HTTPException(404, "Answer not found")
    owner = db.query(ChatSession.client_id).filter(ChatSession.id == msg.session_id).scalar()
    if owner != client_id:
        raise HTTPException(404, "Answer not found")      # never reveal other people's chats
    return msg


def _score_in_langfuse(msg: Message, rating: int, reason: str | None, comment: str | None) -> None:
    lf = tracing.langfuse_client()
    if lf is None or not msg.trace_id:
        return
    try:
        lf.create_score(trace_id=msg.trace_id, name="user_feedback", value=float(rating), data_type="NUMERIC",
                        comment=", ".join(x for x in (reason, comment) if x) or None)
    except Exception as e:  # noqa: BLE001 — feedback is saved even if Langfuse is down
        logger.debug("Langfuse feedback score failed: %s", e)


@router.post("/api/feedback")
def give_feedback(body: FeedbackIn, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    if not features.enabled("feedback"):
        raise HTTPException(404, "Feedback is turned off")
    msg = _owned_answer(db, body.message_id, x_client_id)
    reason = body.reason if body.rating == -1 else None
    comment = (body.comment or "").strip() or None
    row = db.query(Feedback).filter(Feedback.message_id == msg.id, Feedback.client_id == x_client_id).first()
    if row is None:
        row = Feedback(message_id=msg.id, session_id=msg.session_id, client_id=x_client_id, mode=msg.mode)
        db.add(row)
    row.rating, row.reason, row.comment = body.rating, reason, comment
    db.commit()
    _score_in_langfuse(msg, body.rating, reason, comment)
    return {"message_id": msg.id, "rating": row.rating, "reason": row.reason}


@router.delete("/api/feedback/{message_id}")
def remove_feedback(message_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _owned_answer(db, message_id, x_client_id)
    db.query(Feedback).filter(Feedback.message_id == message_id, Feedback.client_id == x_client_id).delete()
    db.commit()
    return {"success": True}


@router.get("/api/quality")
def quality(days: int = 30, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    days = max(1, min(days, 90))
    since = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)).replace(tzinfo=None)
    rows = db.query(Feedback).filter(Feedback.updated_at >= since).all()

    up = sum(r.rating == 1 for r in rows)
    down = len(rows) - up
    by_mode: dict[str, dict[str, int]] = defaultdict(lambda: {"up": 0, "down": 0})
    daily: dict[str, dict[str, int]] = defaultdict(lambda: {"up": 0, "down": 0})
    for r in rows:
        key = "up" if r.rating == 1 else "down"
        by_mode[r.mode or "unknown"][key] += 1
        daily[(r.updated_at or r.created_at).strftime("%Y-%m-%d")][key] += 1
    reasons = Counter(r.reason or "unspecified" for r in rows if r.rating == -1)

    mine = []
    if x_client_id:
        own = (db.query(Feedback, Message)
               .join(Message, Message.id == Feedback.message_id)
               .filter(Feedback.client_id == x_client_id, Feedback.rating == -1)
               .order_by(Feedback.updated_at.desc()).limit(10).all())
        for f, m in own:
            question = (db.query(Message.content)
                        .filter(Message.session_id == m.session_id, Message.role == "user", Message.created_at <= m.created_at)
                        .order_by(Message.created_at.desc()).limit(1).scalar())
            mine.append({"message_id": m.id, "session_id": m.session_id, "question": (question or "")[:200],
                         "answer": m.content[:300], "reason": f.reason, "comment": f.comment, "mode": m.mode})

    return {
        "days": days,
        "total": len(rows), "up": up, "down": down,
        "satisfaction": round(up / len(rows), 3) if rows else None,
        "reasons": {k: reasons.get(k, 0) for k in (*REASONS, "unspecified")},
        "by_mode": dict(by_mode),
        "daily": [{"day": d, **v} for d, v in sorted(daily.items())],
        "my_thumbs_down": mine,
    }
