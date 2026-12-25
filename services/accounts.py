"""
A1 optional sign-in (TRD §6 A1): accounts on top of the anonymous client-id model.

DocuMind's data belongs to an owner string in `client_id` columns. Anonymous browsers own their random client id.
A signed-in person owns an **account key** (`acct_<hash>`), and the API middleware swaps it in for the browser's
id on every request that carries a valid sign-in token. Every existing ownership check (`client_id == ...`)
therefore works for accounts unchanged. No query had to learn a second owner column, so no filter can be
forgotten.

  * **Sign-in token.** The web app (Auth.js, Google or GitHub) signs a short-lived HS256 JWT with
    API_AUTH_SECRET, which it shares with this API: iss "documind-web", aud "documind-api",
    sub "<provider>:<provider account id>", and optionally `eh`, a SHA-256 of the lower-cased email. Raw emails
    and provider tokens never reach the API.
  * **Account key** = "acct_" + SHA-256("documind-account:" + sub)[:32]. The key is never accepted from a
    client. A request whose X-Client-Id starts with "acct_" without a valid token is refused, so knowing someone's
    GitHub id doesn't help.
  * **Device links** for things that can't hold a sign-in session: the browser extension (D4 pairing while
    signed in) and AI assistants over MCP. A link is a random "dvl_" key, of which only the hash is stored, and
    it maps to the account. A link can be listed and revoked, and deleting the account removes it.
  * **Claim.** On sign-in, the browser's anonymous rows move to the account in one transaction (claim_device).
  * **Delete.** Removes every row, file and link of the account (delete_account).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import os
import re
import secrets
import time
import uuid

import jwt
from sqlalchemy import Column, DateTime, String

from models.database import Base, SessionLocal

logger = logging.getLogger(__name__)

ACCOUNT_PREFIX = "acct_"
LINK_PREFIX = "dvl_"
ISSUER, AUDIENCE = "documind-web", "documind-api"
MAX_TOKEN_LIFETIME = 3600          # seconds: the web app mints 10-minute tokens; anything longer is refused
LINK_LABELS = ("extension", "assistant")
MAX_LINKS = 20                     # per account
_SUB = re.compile(r"^(google|github):[A-Za-z0-9_.@-]{1,128}$")


class User(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True)                 # the account key, acct_...
    provider = Column(String, nullable=False)             # google | github
    email_hash = Column(String)                           # SHA-256 of the lower-cased email, never the email
    created_at = Column(DateTime, nullable=False)
    last_seen_at = Column(DateTime)


class DeviceLink(Base):
    __tablename__ = "device_links"
    id = Column(String, primary_key=True)                 # public id, for listing and revoking
    key_hash = Column(String, nullable=False, unique=True, index=True)
    user_id = Column(String, nullable=False, index=True)
    label = Column(String, nullable=False)                # extension | assistant
    created_at = Column(DateTime, nullable=False)
    last_used_at = Column(DateTime)




class AuthError(Exception):
    """A sign-in token or device link that can't be accepted; the message is shown to the user."""


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def secret() -> str:
    return os.getenv("API_AUTH_SECRET", "").strip()


def enabled() -> bool:
    """Accounts work only when the web app and the API share a signing secret of real length."""
    return len(secret()) >= 32


def account_key(sub: str) -> str:
    return ACCOUNT_PREFIX + hashlib.sha256(f"documind-account:{sub}".encode()).hexdigest()[:32]


def is_account(owner: str | None) -> bool:
    return bool(owner) and owner.startswith(ACCOUNT_PREFIX)


def is_reserved(client_id: str | None) -> bool:
    """Owner strings a caller may never present as its own anonymous id (accounts, links, the demo owner)."""
    return bool(client_id) and client_id.startswith((ACCOUNT_PREFIX, LINK_PREFIX, "__"))


# ── Sign-in tokens ─────────────────────────────────────

def verify_token(token: str) -> dict:
    """The claims of a valid sign-in token from the web app; raises AuthError otherwise."""
    if not enabled():
        raise AuthError("Sign-in isn't set up on this server.")
    try:
        claims = jwt.decode(token, secret(), algorithms=["HS256"], audience=AUDIENCE, issuer=ISSUER,
                            options={"require": ["exp", "iat", "sub"]}, leeway=30)
    except jwt.ExpiredSignatureError as e:
        raise AuthError("Your sign-in expired. Reload the page.") from e
    except jwt.PyJWTError as e:
        raise AuthError("Your sign-in couldn't be checked. Sign in again.") from e
    if claims["exp"] - claims["iat"] > MAX_TOKEN_LIFETIME or not _SUB.match(str(claims["sub"])):
        raise AuthError("Your sign-in couldn't be checked. Sign in again.")
    return claims


def mint_token(sub: str, email_hash: str | None = None, ttl: int = 600) -> str:
    """What the web app does (lib/account-token.ts); used by tests and local tools."""
    now = int(time.time())
    claims = {"iss": ISSUER, "aud": AUDIENCE, "sub": sub, "iat": now, "exp": now + ttl}
    if email_hash:
        claims["eh"] = email_hash
    return jwt.encode(claims, secret(), algorithm="HS256")


_seen: dict[str, float] = {}          # account key -> monotonic time its row was last touched


def ensure_user(claims: dict) -> str:
    """The account key for these claims; creates the User row on first sight and touches it about hourly."""
    sub = str(claims["sub"])
    key = account_key(sub)
    if time.monotonic() - _seen.get(key, -1e9) < 3600:
        return key
    eh = claims.get("eh")
    eh = eh if isinstance(eh, str) and re.fullmatch(r"[0-9a-f]{64}", eh) else None
    db = SessionLocal()
    try:
        row = db.get(User, key)
        if row is None:
            db.add(User(id=key, provider=sub.split(":", 1)[0], email_hash=eh, created_at=_now(), last_seen_at=_now()))
        else:
            row.last_seen_at = _now()
            if eh:
                row.email_hash = eh
        db.commit()
    except Exception:  # noqa: BLE001 — a race creating the same row: the other request made it
        db.rollback()
    finally:
        db.close()
    _seen[key] = time.monotonic()
    return key


# ── Device links ───────────────────────────────────────

def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_link(user_id: str, label: str) -> dict:
    """A new device key for this account. The key itself is returned once and never stored."""
    if not is_account(user_id) or label not in LINK_LABELS:
        raise AuthError("Only a signed-in account can link a device.")
    key = LINK_PREFIX + secrets.token_urlsafe(32)
    db = SessionLocal()
    try:
        rows = db.query(DeviceLink).filter(DeviceLink.user_id == user_id).order_by(DeviceLink.created_at).all()
        for old in rows[: max(0, len(rows) - MAX_LINKS + 1)]:      # keep at most MAX_LINKS: the oldest go
            db.delete(old)
        row = DeviceLink(id=str(uuid.uuid4()), key_hash=_hash(key), user_id=user_id, label=label, created_at=_now())
        db.add(row)
        db.commit()
        return {"id": row.id, "key": key, "label": label, "created_at": row.created_at.isoformat()}
    finally:
        db.close()


def resolve_link(key: str) -> str | None:
    """The account a device key belongs to, or None if it was revoked or never existed."""
    if not key.startswith(LINK_PREFIX) or len(key) > 100:
        return None
    db = SessionLocal()
    try:
        row = db.query(DeviceLink).filter(DeviceLink.key_hash == _hash(key)).first()
        if row is None:
            return None
        used = row.last_used_at
        if used is None or _now() - (used if used.tzinfo else used.replace(tzinfo=dt.timezone.utc)) > dt.timedelta(hours=1):
            row.last_used_at = _now()
            db.commit()
        return row.user_id
    finally:
        db.close()


def list_links(user_id: str) -> list[dict]:
    db = SessionLocal()
    try:
        rows = db.query(DeviceLink).filter(DeviceLink.user_id == user_id).order_by(DeviceLink.created_at.desc()).all()
        iso = lambda t: (t if t is None or t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).isoformat() if t else None  # noqa: E731
        return [{"id": r.id, "label": r.label, "created_at": iso(r.created_at), "last_used_at": iso(r.last_used_at)}
                for r in rows]
    finally:
        db.close()


def revoke_link(user_id: str, link_id: str) -> bool:
    db = SessionLocal()
    try:
        n = db.query(DeviceLink).filter(DeviceLink.id == link_id, DeviceLink.user_id == user_id).delete()
        db.commit()
        return n == 1
    finally:
        db.close()


def resolve_client(client_id: str | None) -> str | None:
    """
    The owner a raw client id stands for, for callers without a sign-in token (extension, MCP):
    an anonymous id is itself, a device key is its account, and an account key or reserved id is refused (AuthError).
    """
    if not client_id:
        return client_id
    if client_id.startswith(LINK_PREFIX):
        owner = resolve_link(client_id)
        if owner is None:
            raise AuthError("This device was unlinked from its DocuMind account. Pair it again from Settings.")
        return owner
    if is_reserved(client_id):
        raise AuthError("Sign in again to use your DocuMind account.")
    return client_id


# ── Claim and delete ───────────────────────────────────

def _owned_tables():
    """(model, column) for every row that belongs to an owner."""
    from models.database import (
        ChatSession,
        Collection,
        CollectionInvite,
        CollectionMember,
        Comment,
        DocArtifact,
        Document,
        Feedback,
        Pin,
        ShareLink,
    )
    from services.connectors.store import OWNED
    from services.mcp_oauth import OWNED as MCP_OWNED
    from services.queue import Job
    from services.telegram import TelegramLink

    return [Document, ChatSession, Feedback, ShareLink, DocArtifact, Job, Collection, Pin,
            CollectionMember, CollectionInvite, Comment, *OWNED, *MCP_OWNED, TelegramLink]


def claim_device(user_id: str, device_id: str) -> dict:
    """
    Move everything this browser made anonymously into the account, in one transaction. Re-running it is
    harmless (nothing is left to move). The anonymous id keeps working afterwards, as an empty library.
    """
    if not is_account(user_id):
        raise AuthError("Sign in to keep this browser's documents.")
    return bring_over(user_id, device_id)


def bring_over(user_id: str, device_id: str) -> dict:
    """Moves everything an anonymous id owns into another library (an account's, or the one an extension is paired with)."""
    from models.database import Feedback
    from services import distill
    from services.pairing import PairCode

    if not device_id or device_id == user_id or is_reserved(device_id) or is_account(device_id) or len(device_id) > 200:
        return {}
    db = SessionLocal()
    try:
        # A connection or rule the account already has wins over this browser's (one per app, one per tool).
        from services.connectors.store import ConnectorLink, ConnectorRule

        have = {c for (c,) in db.query(ConnectorLink.connector).filter(ConnectorLink.client_id == user_id)}
        if have:
            db.query(ConnectorLink).filter(ConnectorLink.client_id == device_id, ConnectorLink.connector.in_(have)).delete(
                synchronize_session=False)
        for connector, tool in db.query(ConnectorRule.connector, ConnectorRule.tool).filter(ConnectorRule.client_id == user_id).all():
            db.query(ConnectorRule).filter(ConnectorRule.client_id == device_id, ConnectorRule.connector == connector,
                                           ConnectorRule.tool == tool).delete(synchronize_session=False)
        # One vote per (message, owner): a vote the account already has on the same answer wins.
        mine = {m for (m,) in db.query(Feedback.message_id).filter(Feedback.client_id == user_id)}
        if mine:
            db.query(Feedback).filter(Feedback.client_id == device_id, Feedback.message_id.in_(mine)).delete(
                synchronize_session=False)
        from services.team import merge_client

        merge_client(db, device_id, user_id)       # 2.3: in one collection both ways -> one member
        moved = {}
        for model in _owned_tables():
            n = db.query(model).filter(model.client_id == device_id).update({model.client_id: user_id},
                                                                             synchronize_session=False)
            moved[model.__tablename__] = n
        db.query(PairCode).filter(PairCode.client_id == device_id).delete(synchronize_session=False)
        distill.moved(db, device_id, user_id)      # so a later deletion also reaches what was recorded before this
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    if any(moved.values()):
        logger.info("claimed device data into an account: %s", {k: v for k, v in moved.items() if v})
    return moved


def delete_account(user_id: str) -> dict:
    """Everything the account owns: documents (files, indexes, artifacts), chats, votes, share links, links, user."""
    from models.database import (
        ChatSession,
        DocArtifact,
        Document,
        Feedback,
        Message,
        ShareLink,
        UsageCounter,
    )
    from services import answer_cache, distill, persistence
    from services.artifacts import delete_for_doc
    from services.pairing import PairCode
    from services.queue import Job

    if not is_account(user_id):
        raise AuthError("Sign in to delete your account.")
    db = SessionLocal()
    try:
        docs = db.query(Document).filter(Document.client_id == user_id).all()
        doc_ids = [d.id for d in docs]
        for d in docs:
            delete_for_doc(db, d.id)
            db.query(Job).filter(Job.ref == d.id).delete(synchronize_session=False)
            db.delete(d)
        sessions = [s for (s,) in db.query(ChatSession.id).filter(ChatSession.client_id == user_id)]
        if sessions:
            db.query(Message).filter(Message.session_id.in_(sessions)).delete(synchronize_session=False)
            db.query(ShareLink).filter(ShareLink.session_id.in_(sessions)).delete(synchronize_session=False)
            db.query(Feedback).filter(Feedback.session_id.in_(sessions)).delete(synchronize_session=False)
            db.query(ChatSession).filter(ChatSession.id.in_(sessions)).delete(synchronize_session=False)
        db.query(ShareLink).filter(ShareLink.client_id == user_id).delete(synchronize_session=False)
        db.query(Feedback).filter(Feedback.client_id == user_id).delete(synchronize_session=False)
        from models.database import Collection, CollectionDocument
        from services import team

        team.forget_client(db, user_id)            # 2.3: out of other people's collections, comments' words erased
        for d in doc_ids:
            team.forget_document(db, d)
        mine = [c for (c,) in db.query(Collection.id).filter(Collection.client_id == user_id)]
        for c in mine:
            team.forget_collection(db, c)
        if mine:
            db.query(CollectionDocument).filter(CollectionDocument.collection_id.in_(mine)).delete(synchronize_session=False)
            db.query(Collection).filter(Collection.id.in_(mine)).delete(synchronize_session=False)
        if doc_ids:
            db.query(CollectionDocument).filter(CollectionDocument.document_id.in_(doc_ids)).delete(synchronize_session=False)
        from models.database import Pin

        db.query(Pin).filter(Pin.client_id == user_id).delete(synchronize_session=False)     # 2.1 notebook
        # Views of shared (demo) documents stay for everyone; only the "who asked first" note goes.
        db.query(DocArtifact).filter(DocArtifact.client_id == user_id).update({DocArtifact.client_id: None},
                                                                             synchronize_session=False)
        db.query(Job).filter(Job.client_id == user_id).update({Job.client_id: None}, synchronize_session=False)
        db.query(UsageCounter).filter(UsageCounter.key.contains(user_id)).delete(synchronize_session=False)
        db.query(PairCode).filter(PairCode.client_id == user_id).delete(synchronize_session=False)
        from services.connectors.store import OWNED
        from services.mcp_oauth import OWNED as MCP_OWNED
        from services.telegram import TelegramLink

        for model in (*OWNED, *MCP_OWNED, TelegramLink):   # app sign-ins, rules, activity, assistants' tokens and
            #                                                  linked Telegram chats go with the account
            db.query(model).filter(model.client_id == user_id).delete(synchronize_session=False)
        links = db.query(DeviceLink).filter(DeviceLink.user_id == user_id).delete(synchronize_session=False)
        db.query(User).filter(User.id == user_id).delete(synchronize_session=False)
        # Out of every future training set. Documents and chats too: some were filed under a device's id before sign-in.
        distill.forget(db, "source", doc_ids)
        distill.forget(db, "conversation", sessions)
        distill.forget_person(db, user_id)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    # Files and cached answers go once the rows are gone. Not inside the transaction: the cache has its own
    # connection, and SQLite would make it wait for this one's write lock.
    for doc_id in doc_ids:
        persistence.delete_files(doc_id)
        answer_cache.forget(doc_id)
    _seen.pop(user_id, None)
    distill.flush_soon()
    return {"documents": len(doc_ids), "sessions": len(sessions), "links": links}
