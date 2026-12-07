"""
Answer settings per visitor (chunking, top-k, temperature, answer style).

They used to be one global row that any visitor's Settings page rewrote for everyone, with no checks: one
person's "creative" temperature, or a script setting top_k to 10,000, changed every answer on the site. Now
each visitor (X-Client-Id) has their own row in client_settings; fields they never set fall back to
rag_settings row 1, which only the server's defaults (and an operator) change. Values are range-checked to
what the Settings page offers.
"""

from __future__ import annotations

from fastapi import HTTPException
from sqlalchemy.orm import Session

from models.database import ClientSettings, RAGSettings

FIELDS = ("chunk_size", "chunk_overlap", "top_k", "temperature", "response_mode")
RANGES = {"chunk_size": (256, 2048), "chunk_overlap": (0, 512), "top_k": (1, 10), "temperature": (0.0, 1.5)}
MODES = ("concise", "balanced", "detailed")
FALLBACK = {"chunk_size": 1024, "chunk_overlap": 128, "top_k": 5, "temperature": 0.3, "response_mode": "balanced"}


def effective(db: Session, client_id: str | None) -> dict:
    """The settings this visitor's answers and uploads use."""
    base = db.query(RAGSettings).filter(RAGSettings.id == 1).first()
    out = {f: (getattr(base, f) if base and getattr(base, f) is not None else FALLBACK[f]) for f in FIELDS}
    row = db.get(ClientSettings, client_id) if client_id else None
    if row:
        out.update({f: getattr(row, f) for f in FIELDS if getattr(row, f) is not None})
    return out


def validate(changes: dict) -> dict:
    """The changes, checked; 422 with the reason when a value is outside what the Settings page allows."""
    clean = {}
    for field, value in changes.items():
        if value is None or field not in FIELDS:
            continue
        if field == "response_mode":
            if value not in MODES:
                raise HTTPException(422, f"response_mode must be one of {', '.join(MODES)}")
        else:
            lo, hi = RANGES[field]
            if not lo <= value <= hi:
                raise HTTPException(422, f"{field} must be between {lo} and {hi}")
        clean[field] = value
    return clean


def update(db: Session, client_id: str | None, changes: dict) -> dict:
    """Save this visitor's changes (never the defaults) and return their effective settings."""
    if not client_id:
        raise HTTPException(400, "Missing client id")
    clean = validate(changes)
    merged = {**effective(db, client_id), **clean}
    if merged["chunk_overlap"] >= merged["chunk_size"]:
        raise HTTPException(422, "chunk_overlap must be smaller than chunk_size")
    row = db.get(ClientSettings, client_id) or ClientSettings(client_id=client_id)
    for field, value in clean.items():
        setattr(row, field, value)
    db.add(row)
    db.commit()
    return effective(db, client_id)
