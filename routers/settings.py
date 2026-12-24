import os

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config import INDEX_DIR, UPLOAD_DIR  # Assumed UPLOAD_DIR is exported here
from models.database import Document, get_db
from services import rag_settings

router = APIRouter(prefix="/api/settings", tags=["settings"])

class SettingsUpdate(BaseModel):
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    top_k: int | None = None
    temperature: float | None = None
    response_mode: str | None = None

def get_dir_size(path: str) -> float:
    if not os.path.exists(path):
        return 0.0
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return round(total / (1024 * 1024), 2)

@router.get("/storage-stats")
def get_storage_stats(x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    from models.database import Document

    docs = db.query(Document).filter(Document.client_id == x_client_id).all()
    total_bytes = sum(d.file_size for d in docs if d.file_size is not None)
    documents_mb = round(total_bytes / (1024 * 1024), 2)
    index_mb = documents_mb

    return {
        "documents_mb": documents_mb,
        "index_mb": index_mb,
        "total_mb": round(documents_mb + index_mb, 2),
        "max_mb": 100,
        "document_count": len(docs)
    }

@router.get("/")
def get_settings(x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """This visitor's answer settings (their own changes over the defaults)."""
    return rag_settings.effective(db, x_client_id)


@router.put("/")
def update_settings(body: SettingsUpdate, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """Change this visitor's settings only; values outside what the Settings page offers are refused (422)."""
    rag_settings.update(db, x_client_id, body.model_dump())
    return {"success": True}

@router.delete("/storage")
def clear_storage(x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    from services import distill, index_cache
    from services.tracing import anonymous_user

    docs = db.query(Document).filter(Document.client_id == x_client_id).all()
    for doc in docs:
        doc_id = doc.id
        # Delete uploaded files
        for ext in ["pdf", "docx", "txt"]:
            path = os.path.join(UPLOAD_DIR, f"{doc_id}.{ext}")
            if os.path.exists(path):
                os.remove(path)
                
        # Delete FAISS index
        for suffix in [".index", "_meta.json"]:
            path = os.path.join(INDEX_DIR, f"{doc_id}{suffix}")
            if os.path.exists(path):
                os.remove(path)
        index_cache.forget(doc_id)

        db.delete(doc)
        
    distill.forget(db, "source", [d.id for d in docs])     # and out of every future training set
    distill.forget(db, "user", [anonymous_user(x_client_id) or ""])
    db.commit()
    distill.flush_soon()
    return {"success": True, "message": "All documents and indexes deleted."}