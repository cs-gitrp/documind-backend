"""
Shared demo documents: always available to every visitor, read-only.

The three benchmark documents (two public-domain NIST publications and a fictional
company report) are ingested at startup under a reserved client id, with fixed ids so
links and chats survive restarts. Visitors see them next to their own uploads, can chat
with them, and can't rename or delete them.
"""

from __future__ import annotations

import logging
import os
import shutil
import uuid
from pathlib import Path

from config import UPLOAD_DIR

logger = logging.getLogger(__name__)

DEMO_CLIENT = "__demo__"
CORPUS = Path(__file__).resolve().parents[1] / "evals" / "benchmark" / "corpus"

# (source file, display name)
DEMO_DOCS = [
    ("nist-csf-2.0.pdf", "NIST Cybersecurity Framework 2.0.pdf"),
    ("nist-ai-rmf-1.0.pdf", "NIST AI Risk Management Framework 1.0.pdf"),
    ("northwind-q3-2026.txt", "Northwind Q3 2026 business review (fictional).txt"),
]


def demo_id(source: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"documind-demo/{source}"))


def is_demo(doc) -> bool:
    return doc is not None and doc.client_id == DEMO_CLIENT


def visible_to(client_id: str | None):
    """SQLAlchemy filter: the caller's own documents plus the shared demo documents."""
    from sqlalchemy import or_

    from models.database import Document

    return or_(Document.client_id == client_id, Document.client_id == DEMO_CLIENT) if client_id else Document.client_id == DEMO_CLIENT


def _real_file(src: Path) -> Path:
    """
    The corpus PDFs are stored with Git LFS, and a Hugging Face Space build can check out the
    LFS *pointer* (a 130-byte text file) instead of the PDF. Fetch the real file from the
    Space's own repository in that case (SPACE_ID is set by the Spaces runtime).
    """
    with open(src, "rb") as f:
        if not f.read(40).startswith(b"version https://git-lfs"):
            return src
    space = os.getenv("SPACE_ID")
    if not space:
        raise FileNotFoundError(f"{src.name} is a Git LFS pointer; run `git lfs pull` to get the file")
    from huggingface_hub import hf_hub_download

    rel = src.relative_to(Path(__file__).resolve().parents[1]).as_posix()
    return Path(hf_hub_download(space, rel, repo_type="space"))


def seed() -> int:
    """Ingest any demo document that isn't indexed yet. Returns how many were (re)built."""
    from models.database import Document, SessionLocal
    from services.ingestion import run_ingestion

    built = 0
    db = SessionLocal()
    try:
        for source, name in DEMO_DOCS:
            src = CORPUS / source
            if not src.exists():
                continue
            doc_id = demo_id(source)
            ext = src.suffix.lstrip(".")
            doc = db.get(Document, doc_id)
            if doc and doc.status == "indexed":
                continue
            target = Path(UPLOAD_DIR) / f"{doc_id}.{ext}"
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copyfile(_real_file(src), target)
            except Exception as e:  # noqa: BLE001
                logger.warning("demo document %s unavailable: %s", source, e)
                continue
            if doc is None:
                doc = Document(id=doc_id, filename=name, file_type=ext, client_id=DEMO_CLIENT)
                db.add(doc)
            doc.file_size = target.stat().st_size
            doc.status = "processing"
            db.commit()
            try:
                result = run_ingestion(str(target), ext, doc_id)
                doc.status, doc.page_count, doc.chunk_count = "indexed", result["page_count"], result["chunk_count"]
                doc.faiss_index_path, doc.summary = result["index_path"], result["summary"]
                built += 1
            except Exception as e:  # noqa: BLE001 — one bad demo doc mustn't stop the others
                logger.warning("demo document %s failed: %s", source, e)
                doc.status = "failed"
            db.commit()
    finally:
        db.close()
    return built
