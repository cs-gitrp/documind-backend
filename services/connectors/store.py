"""
Connector storage: who connected which app, the encrypted sign-in, each tool's rule, and what was done.

Everything is owned like documents (the `client_id` column holds the browser id or the account key), so A1's
claim moves it on sign-in and account deletion removes it (services/accounts.py lists these tables).

Secrets (OAuth tokens, PKCE verifiers, dynamically registered client credentials) are encrypted with Fernet
(AES-128-CBC + HMAC-SHA256) under a key derived from CONNECTORS_SECRET, or API_AUTH_SECRET when that is unset.
The database snapshot that is mirrored to the private dataset therefore never holds a usable token. Changing
the secret only means reconnecting.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import uuid

from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from sqlalchemy import Column, DateTime, Index, String, Text, UniqueConstraint

from models.database import Base, SessionLocal, engine


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def aware(t: dt.datetime | None) -> dt.datetime | None:
    return t if t is None or t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


class ConnectorLink(Base):
    """One connected app for one owner."""
    __tablename__ = "connector_links"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    client_id = Column(String, nullable=False, index=True)
    connector = Column(String, nullable=False)
    status = Column(String, nullable=False, default="connected")     # connected | expired
    label = Column(String)                                           # e.g. the Notion workspace name
    secret = Column(Text)                                            # encrypted JSON: tokens
    created_at = Column(DateTime, default=now)
    last_used_at = Column(DateTime)
    __table_args__ = (UniqueConstraint("client_id", "connector", name="uq_connector_owner"),)


class ConnectorRule(Base):
    __tablename__ = "connector_rules"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    client_id = Column(String, nullable=False, index=True)
    connector = Column(String, nullable=False)
    tool = Column(String, nullable=False)
    mode = Column(String, nullable=False)                            # on | ask | off
    __table_args__ = (UniqueConstraint("client_id", "connector", "tool", name="uq_connector_rule"),)


class ConnectorActivity(Base):
    __tablename__ = "connector_activity"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    client_id = Column(String, nullable=False)
    connector = Column(String, nullable=False)
    tool = Column(String, nullable=False)
    actor = Column(String, nullable=False)                           # you | assistant
    status = Column(String, nullable=False)                          # ok | failed | refused
    summary = Column(Text)                                           # short, shown in Activity (no page content)
    created_at = Column(DateTime, default=now)
    __table_args__ = (Index("ix_connector_activity_owner", "client_id", "connector", "created_at"),)


class ConnectorClient(Base):
    """A client registration DocuMind got from an app's authorization server (dynamic registration), per callback."""
    __tablename__ = "connector_clients"
    key = Column(String, primary_key=True)                           # connector + redirect URI hash
    secret = Column(Text, nullable=False)                            # encrypted JSON: client_id (+ secret), metadata
    created_at = Column(DateTime, default=now)


class ConnectorState(Base):
    """An OAuth sign-in in progress: who started it, the PKCE verifier and where to return. Single use, 10 min."""
    __tablename__ = "connector_states"
    state_hash = Column(String, primary_key=True)
    client_id = Column(String, nullable=False)
    connector = Column(String, nullable=False)
    secret = Column(Text, nullable=False)                            # encrypted JSON: verifier, return_to, redirect
    created_at = Column(DateTime, default=now)


Base.metadata.create_all(bind=engine, tables=[ConnectorLink.__table__, ConnectorRule.__table__, ConnectorActivity.__table__,
                                              ConnectorClient.__table__, ConnectorState.__table__])

OWNED = (ConnectorLink, ConnectorRule, ConnectorActivity, ConnectorState)


# ── Encryption ─────────────────────────────────────────

def _fernet() -> Fernet:
    seed = (os.getenv("CONNECTORS_SECRET") or os.getenv("API_AUTH_SECRET") or "").strip()
    if len(seed) < 32:
        raise RuntimeError("Connectors need CONNECTORS_SECRET (or API_AUTH_SECRET), at least 32 characters.")
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=b"documind-connectors", info=b"tokens v1").derive(seed.encode())
    return Fernet(base64.urlsafe_b64encode(key))


def configured() -> bool:
    try:
        _fernet()
        return True
    except RuntimeError:
        return False


def seal(data: dict) -> str:
    return _fernet().encrypt(json.dumps(data).encode()).decode()


def unseal(blob: str | None) -> dict:
    if not blob:
        return {}
    try:
        return json.loads(_fernet().decrypt(blob.encode()))
    except (InvalidToken, ValueError):
        return {}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


# ── Links ──────────────────────────────────────────────

def get_link(owner: str, connector: str) -> ConnectorLink | None:
    db = SessionLocal()
    try:
        return db.query(ConnectorLink).filter(ConnectorLink.client_id == owner, ConnectorLink.connector == connector).first()
    finally:
        db.close()


def save_link(owner: str, connector: str, tokens: dict, label: str | None) -> None:
    db = SessionLocal()
    try:
        row = db.query(ConnectorLink).filter(ConnectorLink.client_id == owner, ConnectorLink.connector == connector).first()
        if row is None:
            row = ConnectorLink(client_id=owner, connector=connector, created_at=now())
            db.add(row)
        row.secret, row.status, row.label = seal(tokens), "connected", label or row.label
        db.commit()
    finally:
        db.close()


def update_tokens(link_id: str, tokens: dict | None, status: str | None = None, used: bool = False) -> None:
    db = SessionLocal()
    try:
        row = db.get(ConnectorLink, link_id)
        if row is None:
            return
        if tokens is not None:
            row.secret = seal(tokens)
        if status:
            row.status = status
        if used:
            row.last_used_at = now()
        db.commit()
    finally:
        db.close()


def delete_link(owner: str, connector: str) -> bool:
    db = SessionLocal()
    try:
        n = db.query(ConnectorLink).filter(ConnectorLink.client_id == owner, ConnectorLink.connector == connector).delete()
        db.query(ConnectorState).filter(ConnectorState.client_id == owner, ConnectorState.connector == connector).delete()
        db.commit()
        return n > 0
    finally:
        db.close()


# ── Rules ──────────────────────────────────────────────

def rules(owner: str, connector: str) -> dict[str, str]:
    db = SessionLocal()
    try:
        return {r.tool: r.mode for r in db.query(ConnectorRule).filter(ConnectorRule.client_id == owner,
                                                                         ConnectorRule.connector == connector)}
    finally:
        db.close()


def set_rule(owner: str, connector: str, tool: str, mode: str) -> None:
    db = SessionLocal()
    try:
        row = db.query(ConnectorRule).filter(ConnectorRule.client_id == owner, ConnectorRule.connector == connector,
                                             ConnectorRule.tool == tool).first()
        if row is None:
            db.add(ConnectorRule(client_id=owner, connector=connector, tool=tool, mode=mode))
        else:
            row.mode = mode
        db.commit()
    finally:
        db.close()


# ── Activity ───────────────────────────────────────────

KEEP_ACTIVITY = 200


def log(owner: str, connector: str, tool: str, status: str, summary: str, actor: str = "you") -> None:
    db = SessionLocal()
    try:
        db.add(ConnectorActivity(client_id=owner, connector=connector, tool=tool, actor=actor, status=status,
                                 summary=summary[:300], created_at=now()))
        old = (db.query(ConnectorActivity.id).filter(ConnectorActivity.client_id == owner)
               .order_by(ConnectorActivity.created_at.desc()).offset(KEEP_ACTIVITY).all())
        if old:
            db.query(ConnectorActivity).filter(ConnectorActivity.id.in_([o for (o,) in old])).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()


def activity(owner: str, connector: str, limit: int = 30) -> list[dict]:
    db = SessionLocal()
    try:
        rows = (db.query(ConnectorActivity).filter(ConnectorActivity.client_id == owner, ConnectorActivity.connector == connector)
                .order_by(ConnectorActivity.created_at.desc()).limit(limit).all())
        return [{"tool": r.tool, "actor": r.actor, "status": r.status, "summary": r.summary,
                 "at": aware(r.created_at).isoformat()} for r in rows]
    finally:
        db.close()


# ── Client registrations and sign-ins in progress ─────

def client_registration(connector: str, redirect_uri: str) -> dict | None:
    db = SessionLocal()
    try:
        row = db.get(ConnectorClient, digest(f"{connector}|{redirect_uri}"))
        return unseal(row.secret) if row else None
    finally:
        db.close()


def save_client_registration(connector: str, redirect_uri: str, data: dict) -> None:
    db = SessionLocal()
    try:
        key = digest(f"{connector}|{redirect_uri}")
        row = db.get(ConnectorClient, key)
        if row is None:
            db.add(ConnectorClient(key=key, secret=seal(data), created_at=now()))
        else:
            row.secret = seal(data)
        db.commit()
    finally:
        db.close()


def forget_client_registration(connector: str, redirect_uri: str) -> None:
    db = SessionLocal()
    try:
        db.query(ConnectorClient).filter(ConnectorClient.key == digest(f"{connector}|{redirect_uri}")).delete()
        db.commit()
    finally:
        db.close()


STATE_TTL = dt.timedelta(minutes=10)


def save_state(state: str, owner: str, connector: str, data: dict) -> None:
    db = SessionLocal()
    try:
        db.query(ConnectorState).filter(ConnectorState.created_at < (now() - STATE_TTL).replace(tzinfo=None)).delete()
        db.add(ConnectorState(state_hash=digest(state), client_id=owner, connector=connector, secret=seal(data), created_at=now()))
        db.commit()
    finally:
        db.close()


def take_state(state: str, connector: str) -> tuple[str, dict] | None:
    """The owner and data of a sign-in in progress; used up on first read. None if unknown, used or expired."""
    db = SessionLocal()
    try:
        row = db.get(ConnectorState, digest(state or ""))
        if row is None or row.connector != connector:
            return None
        owner, data, created = row.client_id, unseal(row.secret), aware(row.created_at)
        db.delete(row)
        db.commit()
        if now() - created > STATE_TTL or not data:
            return None
        return owner, data
    finally:
        db.close()
