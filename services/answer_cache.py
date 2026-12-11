"""
C3 Answer cache (PRD C3, TRD §6 C3): a repeated or reworded first question about a document is answered
instantly from an earlier answer, marked "cached".

A hit needs all of:
  * the same document, pipeline version and answer settings (mode, response style, language, reading level,
    voice, visual);
  * a question embedding within cosine 0.95 of the cached one;
  * the same signature: numbers, years and quarters, names, and negations. "Q3 revenue" never hits "Q4
    revenue", "who is not covered" never hits "who is covered" (they embed almost the same).
Only first turns are cached (follow-ups depend on the conversation). Answers that failed or tripped the output
guard are never stored. Entries go when their document is deleted.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import uuid

import numpy as np
from sqlalchemy import Column, DateTime, String, Text

from models.database import Base, SessionLocal, engine
from services import features

logger = logging.getLogger(__name__)
features.register("answer_cache", default=True)

PIPELINE = "rag-v3"            # bump when retrieval or the answer prompt changes: old answers stop matching
SIMILARITY = 0.95
MAX_PER_DOC = 500

_NEGATION = re.compile(r"\b(not|no|never|without|except|excluding|unless|neither|nor|none|cannot|nobody|nothing|"
                       r"nowhere)\b|n't\b", re.I)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_QUARTER = re.compile(r"\b(q[1-4]|h[12]|fy\s?\d{2,4})\b", re.I)
_NAME = re.compile(r"(?<!^)(?<![.?!]\s)\b[A-Z][a-zA-Z0-9&-]{1,}\b|\b[A-Z]{2,}\b")
_STOP_NAMES = {"what", "how", "why", "which", "who", "when", "where", "does", "do", "is", "are", "can", "the", "i"}
# Words that flip or pin down a question while barely moving its embedding: number and ordinal words, months
# and days, and opposite pairs. Any of them in a question must match exactly.
_PINNED = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|first|second|third|fourth|fifth|sixth|"
    r"seventh|eighth|ninth|tenth|last|final|next|previous|prior|current|latest|earliest|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|annual|quarterly|monthly|weekly|daily|"
    r"highest|lowest|most|least|largest|smallest|biggest|best|worst|max\w*|min\w*|top|bottom|"
    r"increase\w*|decrease\w*|rise|rose|fall|fell|drop\w*|grow\w*|decline\w*|gain\w*|loss\w*|"
    r"more|less|fewer|before|after|above|below|over|under|start|end|begin\w*|cause\w*|effect\w*|"
    r"advantage\w*|disadvantage\w*|benefit\w*|risk\w*|pros|cons|for|against|internal|external|"
    # quantity and modality: "who else", "all/some", "may/must"
    r"else|other|others|another|besides|additional|only|all|some|any|every|each|both|either|always|sometimes|"
    r"must|may|might|should|shall|can|could|will|would|required|optional)\b",
    re.I,
)


class CachedAnswer(Base):
    __tablename__ = "answer_cache"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    doc_id = Column(String, nullable=False, index=True)
    key = Column(String, nullable=False, index=True)          # pipeline + settings
    signature = Column(String, nullable=False)
    question = Column(Text, nullable=False)
    embedding = Column(Text, nullable=False)                  # JSON list (384 floats)
    answer = Column(Text, nullable=False)
    sources = Column(Text, nullable=False)
    extra = Column(Text)                                      # JSON: visual / coverage carried with the answer
    created_at = Column(DateTime, default=lambda: dt.datetime.now(dt.timezone.utc))


Base.metadata.create_all(bind=engine, tables=[CachedAnswer.__table__])


def signature(question: str) -> str:
    """What must match exactly for two questions to share an answer: numbers, periods, names, negation."""
    q = question.strip()
    nums = sorted({n.replace(",", "") for n in _NUMBER.findall(q)})
    periods = sorted({p.lower().replace(" ", "") for p in _QUARTER.findall(q)})
    names = sorted({n.lower() for n in _NAME.findall(q) if n.lower() not in _STOP_NAMES})
    neg = bool(_NEGATION.search(q))
    pinned = sorted(w.lower() for w in _PINNED.findall(q))       # counted: "all other" vs "what other ... all other"
    return json.dumps({"n": nums, "p": periods, "e": names, "neg": neg, "w": pinned}, sort_keys=True)


def settings_key(mode: str, response_mode: str, language: str, level: str, spoken: bool, visual: bool) -> str:
    return "|".join([PIPELINE, mode, response_mode, language, level, "voice" if spoken else "text", "visual" if visual else "plain"])


def _embed(text: str) -> np.ndarray:
    from services.embeddings import get_model

    return get_model().encode([text])[0]


def lookup(doc_id: str, question: str, key: str) -> dict | None:
    """The cached answer for an equivalent question, or None."""
    sig = signature(question)
    db = SessionLocal()
    try:
        rows = db.query(CachedAnswer).filter(CachedAnswer.doc_id == doc_id, CachedAnswer.key == key,
                                             CachedAnswer.signature == sig).all()
    finally:
        db.close()
    if not rows:
        return None
    v = _embed(question)
    best, best_sim = None, 0.0
    for r in rows:
        sim = float(np.dot(v, np.array(json.loads(r.embedding), dtype=np.float32)))
        if sim > best_sim:
            best, best_sim = r, sim
    if best is None or best_sim < SIMILARITY:
        return None
    return {"answer": best.answer, "sources": json.loads(best.sources), "extra": json.loads(best.extra or "{}"),
            "question": best.question, "similarity": round(best_sim, 4),
            "created_at": best.created_at.isoformat() + "Z" if best.created_at else None}


def store(doc_id: str, question: str, key: str, answer: str, sources: list, extra: dict | None = None) -> None:
    """Remember an answer. Never raises: the cache must not break answering."""
    try:
        db = SessionLocal()
        try:
            db.add(CachedAnswer(doc_id=doc_id, key=key, signature=signature(question), question=question,
                                embedding=json.dumps([round(float(x), 6) for x in _embed(question)]), answer=answer,
                                sources=json.dumps(sources, default=float), extra=json.dumps(extra or {}, default=float)))
            db.commit()
            n = db.query(CachedAnswer).filter(CachedAnswer.doc_id == doc_id).count()
            if n > MAX_PER_DOC:                                # keep the newest
                old = (db.query(CachedAnswer).filter(CachedAnswer.doc_id == doc_id)
                       .order_by(CachedAnswer.created_at.asc()).limit(n - MAX_PER_DOC).all())
                for r in old:
                    db.delete(r)
                db.commit()
        finally:
            db.close()
    except Exception:  # noqa: BLE001
        logger.exception("answer cache: could not store")


def forget(doc_id: str) -> int:
    db = SessionLocal()
    try:
        n = db.query(CachedAnswer).filter(CachedAnswer.doc_id == doc_id).delete()
        db.commit()
        return n
    finally:
        db.close()
