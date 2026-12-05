import datetime
import uuid

from sqlalchemy import Column, DateTime, Float, Index, Integer, String, Text, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from config import DATABASE_URL

# check_same_thread is a SQLite-only option; passing it to Postgres fails at connect.
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=_connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Helper function to generate timezone-aware UTC timestamps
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

class ChatSession(Base):
    __tablename__ = "chat_sessions"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    title = Column(String)
    document_id = Column(String)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))
    message_count = Column(Integer, default=0)
    client_id = Column(String, nullable=True, default=None)

class Message(Base):
    __tablename__ = "messages"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    session_id = Column(String, nullable=False)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    sources = Column(Text)
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))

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

class RAGSettings(Base):
    __tablename__ = "rag_settings"
    id = Column(Integer, primary_key=True, default=1)
    chunk_size = Column(Integer, default=1024)
    chunk_overlap = Column(Integer, default=128)
    top_k = Column(Integer, default=5)
    temperature = Column(Float, default=0.7)
    response_mode = Column(String, default="detailed")

def init_db():
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    if not db.query(RAGSettings).first():
        db.add(RAGSettings())
        db.commit()
    db.close()