import datetime
import os
import uuid
from contextlib import contextmanager

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from config import DATABASE_URL

# check_same_thread is a SQLite-only option; passing it to Postgres fails at connect. timeout: how long a
# writer waits for another's lock (default 5 s gave "database is locked" under a load test).
_connect_args = {"check_same_thread": False, "timeout": 30} if DATABASE_URL.startswith("sqlite") else {}
# Connection pool: the default 5 + 10 overflow ran out at about 20 concurrent answers in a load test, and
# requests then waited 30 s for a connection. Sized by env; stale non-SQLite connections are tested first.
engine = create_engine(
    DATABASE_URL, connect_args=_connect_args,
    pool_size=int(os.getenv("DB_POOL_SIZE", "10")), max_overflow=int(os.getenv("DB_MAX_OVERFLOW", "30")),
    pool_timeout=float(os.getenv("DB_POOL_TIMEOUT", "15")), pool_pre_ping=not DATABASE_URL.startswith("sqlite"),
)
if DATABASE_URL.startswith("sqlite"):
    from sqlalchemy import event

    @event.listens_for(engine, "connect")
    def _sqlite_wal(dbapi_conn, _record):
        # Write-ahead log: readers don't block the writer and the writer doesn't block readers (the default
        # rollback journal locks the whole file for every write). NORMAL sync is safe with WAL.
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA secure_delete=ON")      # overwrite deleted text; otherwise it stays readable in the file
        cur.close()

# expire_on_commit=False: after a commit, objects keep their values. With the default, reading doc.filename
# later re-queried the database and so held a connection open for a whole streamed answer.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, expire_on_commit=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Helper function to generate timezone-aware UTC timestamps
def utc_iso(dt: datetime.datetime | None) -> str | None:
    """A UTC time as ISO 8601 with a "Z", for the API. Rows read back from SQLite are naive (UTC); a row just created
    in this session, or read from PostgreSQL, is timezone-aware: `isoformat() + "Z"` gave "...+00:00Z" for those,
    which browsers can't parse ("Invalid Date" on a new share link, 9 Dec 2026)."""
    if dt is None:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt.isoformat() + "Z"


def get_utc_now():
    return datetime.datetime.now(datetime.timezone.utc)

class Document(Base):
    __tablename__ = "documents"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String, nullable=False)
    file_type = Column(String, nullable=False)
    file_size = Column(Integer)
    page_count = Column(Integer)
    chunk_count = Column(Integer)
    status = Column(String, default="processing")
    summary = Column(Text)
    upload_date = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    faiss_index_path = Column(String)
    client_id = Column(String, nullable=True, default=None)
    progress = Column(String)            # while processing: "Reading scanned page 3 of 12"
    ingest_report = Column(Text)         # JSON: {"ocr_pages", "skipped_pages", "kinds"} (U1) or the failure reason
    source_url = Column(Text)            # D5: the web page or PDF link it was imported from (shown with citations)
    origin = Column(String)              # where it came from when there's no lasting link to show (e.g. "dropbox")
    previous_id = Column(String, index=True)  # 2.1 version compare: the version this one replaces (same owner)
    language = Column(String)            # ISO code when the text isn't English ("hi", "es"; services/multilingual.py)

class ChatSession(Base):
    __tablename__ = "chat_sessions"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String)
    document_id = Column(String)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    message_count = Column(Integer, default=0)
    client_id = Column(String, nullable=True, default=None)
    sources = Column(Text)        # chats across documents: JSON list of document ids, or "all" (document_id is then empty)

class Message(Base):
    __tablename__ = "messages"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String, nullable=False)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    sources = Column(Text)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    mode = Column(String)          # rag | agent | smalltalk (assistant messages; for quality breakdowns)
    trace_id = Column(String)      # Langfuse trace, so user feedback lands on the right trace
    followups = Column(Text)       # JSON list of suggested next questions (C1), computed after the answer
    route = Column(Text)           # C2 auto mode: JSON {route, intent, reason, confidence, source} for the chip
    visual = Column(Text)          # S4: JSON flow / timeline / table the web app renders (content keeps the text)
    coverage = Column(Text)        # R2: JSON parts covered / not covered (and confidence once calibrated)
    web = Column(Text)             # C4: JSON web lookup (status, sources, providers); content keeps the labelled text

class Feedback(Base):
    """A thumbs up/down on one answer, one per client per message (changeable). See routers/feedback.py."""
    __tablename__ = "feedback"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    message_id = Column(String, nullable=False)
    session_id = Column(String, nullable=False)
    client_id = Column(String, nullable=False)
    rating = Column(Integer, nullable=False)       # +1 or -1
    reason = Column(String)                        # wrong | not_cited | incomplete | other (thumbs down)
    comment = Column(Text)                         # user text: removed with the chat by retention pruning
    mode = Column(String)                          # copied from the message, so stats outlive pruned chats
    created_at = Column(DateTime, default=get_utc_now)
    updated_at = Column(DateTime, default=get_utc_now, onupdate=get_utc_now)

    __table_args__ = (UniqueConstraint("message_id", "client_id", name="uq_feedback_message_client"),)

class LiveScore(Base):
    """R4: the judge's scores for one real answer, sampled nightly (services/live_eval.py). Numbers only: no
    question, answer or passage text is stored, so aggregates can be published."""
    __tablename__ = "live_scores"
    message_id = Column(String, primary_key=True)
    day = Column(String, nullable=False, index=True)       # UTC date the answer was given, YYYY-MM-DD
    mode = Column(String)                                  # rag | agent | brief ...
    claims = Column(Integer)
    groundedness = Column(Float)                           # claims supported by the answer's passages (partial = 0.5)
    citation_accuracy = Column(Float)                      # cited claims whose cited passage supports them
    citation_coverage = Column(Float)                      # claims carrying a citation
    abstained = Column(Integer)                            # 1 = the answer said the document doesn't contain it
    judge = Column(String)                                 # provider:model that judged it
    created_at = Column(DateTime, default=get_utc_now)


class UsageCounter(Base):
    """Per-day usage for the demo's fair-use limits (services/limits.py). key = 'chat:client:<id>' etc."""
    __tablename__ = "usage_counters"
    day = Column(String, primary_key=True)    # YYYY-MM-DD, UTC
    key = Column(String, primary_key=True)
    count = Column(Integer, default=0)

class DocArtifact(Base):
    """
    Something generated from one document (brief, map, quiz, audio …), cached by what produced it.
    payload is JSON validated by the kind's schema; file_path holds binary output (audio, images).
    See services/artifacts.py and docs/product/TRD.md §5.1.
    """
    __tablename__ = "doc_artifacts"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    doc_id = Column(String, nullable=False)
    kind = Column(String, nullable=False)
    params_hash = Column(String, nullable=False)
    params = Column(Text)                       # JSON of the request parameters
    status = Column(String, default="queued")   # queued | running | ready | failed
    payload = Column(Text)                      # JSON
    file_path = Column(String)
    models = Column(Text)                       # JSON list of "provider:model" that produced it
    error = Column(Text)
    client_id = Column(String, nullable=True)   # who asked first (artifacts of shared documents are shared)
    created_at = Column(DateTime, default=get_utc_now)
    updated_at = Column(DateTime, default=get_utc_now, onupdate=get_utc_now)

    __table_args__ = (Index("ix_artifact_lookup", "doc_id", "kind", "params_hash"),)

class Collection(Base):
    """2.1: a named set of documents (a workspace) for one owner. Chats, search and views can be scoped to it."""
    __tablename__ = "collections"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    client_id = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False)
    description = Column(Text)
    created_at = Column(DateTime, default=get_utc_now)
    updated_at = Column(DateTime, default=get_utc_now, onupdate=get_utc_now)


class CollectionDocument(Base):
    """A document in a collection (a document can be in several). Removed with the document or the collection."""
    __tablename__ = "collection_documents"
    collection_id = Column(String, primary_key=True)
    document_id = Column(String, primary_key=True, index=True)
    added_at = Column(DateTime, default=get_utc_now)


class CollectionMember(Base):
    """2.3 team spaces: someone in a shared collection, under the name they gave. The owner gets a row too (for the
    name) the first time they share; who owns it is `Collection.client_id`. See services/team.py."""
    __tablename__ = "collection_members"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))     # the public id: client ids are secrets
    collection_id = Column(String, nullable=False, index=True)
    client_id = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False)
    role = Column(String, nullable=False)           # viewer | editor (owner: the owner's own row)
    joined_at = Column(DateTime, default=get_utc_now)
    seen_at = Column(DateTime)                      # last opened the discussion

    __table_args__ = (UniqueConstraint("collection_id", "client_id", name="uq_collection_member"),)


class CollectionInvite(Base):
    """2.3 team spaces: an invite link. Only the token's hash is kept."""
    __tablename__ = "collection_invites"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    collection_id = Column(String, nullable=False, index=True)
    client_id = Column(String, nullable=False)      # who made it (the owner)
    token_hash = Column(String, nullable=False, unique=True)
    role = Column(String, nullable=False)           # viewer | editor
    uses = Column(Integer, nullable=False, default=0)
    expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=get_utc_now)


class Comment(Base):
    """2.3 team spaces: a comment on a collection, one of its documents, or a passage; or a reply (parent_id)."""
    __tablename__ = "comments"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    collection_id = Column(String, nullable=False, index=True)
    parent_id = Column(String)
    doc_id = Column(String, index=True)
    chunk_id = Column(Integer)
    page = Column(Integer)
    quote = Column(Text)                            # the passage's opening words, copied by the server
    body = Column(Text, nullable=False)
    client_id = Column(String, nullable=False)      # "" once deleted
    author = Column(String, nullable=False)         # their display name when they wrote it
    resolved = Column(Boolean, nullable=False, default=False)
    edited = Column(Boolean, nullable=False, default=False)
    deleted = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=get_utc_now)


class Pin(Base):
    """2.1 notebook: an answer or a passage kept for later. The text is copied, so a pin outlives its chat or
    document; the ids it came from are kept to link back while they exist."""
    __tablename__ = "pins"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    client_id = Column(String, nullable=False, index=True)
    collection_id = Column(String, index=True)      # the notebook it belongs to (None: the general notebook)
    kind = Column(String, nullable=False)           # answer | passage
    text = Column(Text, nullable=False)
    question = Column(Text)                         # answers: what was asked
    sources = Column(Text)                          # answers: JSON [{doc_id, doc_name, page}] the answer cited
    message_id = Column(String)
    session_id = Column(String)
    doc_id = Column(String)                         # passages: where it came from
    doc_name = Column(String)
    chunk_id = Column(Integer)
    page = Column(Integer)
    note = Column(Text)
    created_at = Column(DateTime, default=get_utc_now)
    updated_at = Column(DateTime, default=get_utc_now, onupdate=get_utc_now)


class ShareLink(Base):
    """D3: a read-only public link to one conversation. The id is the secret (128-bit); delete = revoke."""
    __tablename__ = "share_links"
    id = Column(String, primary_key=True)
    session_id = Column(String, nullable=False, unique=True)
    client_id = Column(String, nullable=False)
    created_at = Column(DateTime, default=get_utc_now)

class RAGSettings(Base):
    __tablename__ = "rag_settings"
    id = Column(Integer, primary_key=True, default=1)
    chunk_size = Column(Integer, default=1024)
    chunk_overlap = Column(Integer, default=128)
    top_k = Column(Integer, default=5)
    temperature = Column(Float, default=0.7)
    response_mode = Column(String, default="detailed")


class ClientSettings(Base):
    """One visitor's answer settings; empty fields fall back to rag_settings row 1, the defaults."""
    __tablename__ = "client_settings"
    client_id = Column(String, primary_key=True)
    chunk_size = Column(Integer)
    chunk_overlap = Column(Integer)
    top_k = Column(Integer)
    temperature = Column(Float)
    response_mode = Column(String)
    updated_at = Column(DateTime, default=get_utc_now, onupdate=get_utc_now)


def _add_missing_columns():
    """
    create_all() makes new tables but never alters existing ones, and the production SQLite file is
    restored from a snapshot made by older code. Add any nullable column a model has and the table
    lacks (additive only; nothing is dropped or changed).
    """
    insp = inspect(engine)
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if not insp.has_table(table.name):
                continue
            existing = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name not in existing and col.nullable and not col.primary_key:
                    conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col.type.compile(engine.dialect)}'))

# Several processes start at once in the scaled profile (deploy/scale/): on PostgreSQL two concurrent
# CREATE TABLEs for the same table fail ("duplicate key ... pg_type"), so schema changes take a lock and run
# one process at a time (each then finds the tables made). SQLite (one process) needs none.
_SCHEMA_LOCK_ID = 7_265_001


@contextmanager
def schema_lock():
    if engine.dialect.name != "postgresql":
        yield
        return
    with engine.connect() as conn:
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": _SCHEMA_LOCK_ID})
        conn.commit()
        try:
            yield
        finally:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": _SCHEMA_LOCK_ID})
            conn.commit()


def create_tables(tables=None) -> None:
    """create_all for these tables (all when None), safe with other processes starting at the same time."""
    with schema_lock():
        Base.metadata.create_all(bind=engine, tables=tables)


# Modules with tables of their own. Their tables are made here, at startup after the saved data is restored, never when
# a module is imported: a table made at import time opened the database before the restore replaced it (an outage on
# 11 Dec 2026), or before its folder existed (12 Dec).
TABLE_MODULES = ("services.accounts", "services.answer_cache", "services.connectors.store", "services.distill", "services.mcp_oauth",
                 "services.pairing", "services.queue", "services.telegram", "services.web_lookup")


def init_db():
    import importlib

    for name in TABLE_MODULES:
        importlib.import_module(name)
    with schema_lock():
        Base.metadata.create_all(bind=engine)
        _add_missing_columns()
    db = SessionLocal()
    if not db.query(RAGSettings).first():
        db.add(RAGSettings())
        db.commit()
    db.close()