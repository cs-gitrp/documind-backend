"""
D4 pairing (TRD §6 D4): link the browser extension to the same anonymous library as the web app.

DocuMind has no accounts by default; a browser's library belongs to its random client id. The web app's Settings
shows a short code; typing it into the extension gives the extension that client id, so documents added from the
extension appear in the web app and the other way round.

  * Codes are 8 characters from an alphabet without look-alikes (no 0/O, 1/I/L), shown as XXXX-XXXX: 31^8 ~ 8.5e11
    combinations, and claims are rate-limited per IP, so guessing a live code is not practical.
  * A code is single-use and expires after 10 minutes; starting a new one cancels the client's older codes.
  * Only a hash of the code is stored.
When accounts exist (A1), signing in to the extension replaces pairing; codes stay for anonymous use.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import secrets

from sqlalchemy import Boolean, Column, DateTime, String

from models.database import Base, SessionLocal, engine

ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
LENGTH = 8
TTL = dt.timedelta(minutes=10)


class PairCode(Base):
    __tablename__ = "pair_codes"
    code_hash = Column(String, primary_key=True)
    client_id = Column(String, nullable=False, index=True)
    created_at = Column(DateTime, nullable=False)
    used = Column(Boolean, nullable=False, default=False)


Base.metadata.create_all(bind=engine, tables=[PairCode.__table__])


def _hash(code: str) -> str:
    return hashlib.sha256(code.encode()).hexdigest()


def normalise(code: str) -> str:
    """What the user typed -> the canonical code (case, spaces and dashes don't matter)."""
    return "".join(c for c in code.upper() if c.isalnum())


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def start(client_id: str) -> tuple[str, int]:
    """A new code for this client (older unused codes stop working). Returns (code as XXXX-XXXX, seconds valid)."""
    code = "".join(secrets.choice(ALPHABET) for _ in range(LENGTH))
    db = SessionLocal()
    try:
        db.query(PairCode).filter(PairCode.client_id == client_id, PairCode.used.is_(False)).delete(synchronize_session=False)
        db.query(PairCode).filter(PairCode.created_at < _now() - TTL).delete(synchronize_session=False)
        db.add(PairCode(code_hash=_hash(code), client_id=client_id, created_at=_now(), used=False))
        db.commit()
    finally:
        db.close()
    return f"{code[:4]}-{code[4:]}", int(TTL.total_seconds())


def claim(code: str) -> str | None:
    """The client id a valid, unused, unexpired code belongs to (the code is used up), else None."""
    c = normalise(code)
    if len(c) != LENGTH or any(ch not in ALPHABET for ch in c):
        return None
    db = SessionLocal()
    try:
        row = db.get(PairCode, _hash(c))
        if row is None or row.used:
            return None
        created = row.created_at if row.created_at.tzinfo else row.created_at.replace(tzinfo=dt.timezone.utc)
        if _now() - created > TTL:
            return None
        # Conditional update: two claims racing for one code can't both win.
        n = db.query(PairCode).filter(PairCode.code_hash == row.code_hash, PairCode.used.is_(False)).update(
            {"used": True}, synchronize_session=False)
        db.commit()
        return row.client_id if n == 1 else None
    finally:
        db.close()
