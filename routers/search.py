from fastapi import APIRouter, Depends, Header
from sqlalchemy.orm import Session

from models.database import ChatSession, Document, Message, get_db
from services.demo import visible_to

router = APIRouter(
    prefix="/api/search",
    tags=["search"]
)

@router.get("/")
def search(
    q: str,
    limit: int = 5,
    x_client_id: str | None = Header(None),
    db: Session = Depends(get_db)
):
    limit = max(1, min(limit, 100))
    # Results are scoped to the caller: never return other clients' documents or chats.
    if not q.strip() or not x_client_id:
        return {
            "documents": [],
            "sessions": [],
            "messages": []
        }

    documents = (
        db.query(Document)
        .filter(visible_to(x_client_id), Document.filename.ilike(f"%{q}%"))
        .limit(5)
        .all()
    )

    sessions = (
        db.query(ChatSession)
        .filter(ChatSession.client_id == x_client_id, ChatSession.title.ilike(f"%{q}%"))
        .order_by(ChatSession.created_at.desc())
        .limit(limit)
        .all()
    )

    messages = (
        db.query(Message, ChatSession.document_id)
        .join(ChatSession, Message.session_id == ChatSession.id)
        .filter(ChatSession.client_id == x_client_id, Message.content.ilike(f"%{q}%"))
        .order_by(Message.created_at.desc())
        .limit(limit)
        .all()
    )

    return {
        "documents": [
            {
                "id": d.id,
                "filename": d.filename
            }
            for d in documents
        ],

        "sessions": [
            {
                "id": s.id,
                "title": s.title,
                "document_id": s.document_id
            }
            for s in sessions
        ],

        "messages": [
            {
                "id": m.Message.id,
                "session_id": m.Message.session_id,
                "document_id": m.document_id,
                "preview": m.Message.content[:150]
            }
            for m in messages
        ]
    }

@router.get("/passages")
def search_passages(q: str, collection_id: str | None = None, limit: int = 10,
                    x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """2.1 global search: passages matching `q` across a collection, or across the caller's own library, with document
    and page (services/passage_search.py; no LLM call). Another owner's collection is a 404."""
    from fastapi import HTTPException

    from services import collections as coll
    from services import passage_search

    q = " ".join(q.split())[:300]
    if not q or not x_client_id:
        return {"results": [], "searched": 0, "ms": 0}
    if collection_id:
        from services import access

        if access.find(db, collection_id, x_client_id)[0] is None:
            raise HTTPException(404, "Collection not found")
        docs = [d for d in coll.documents(db, collection_id, x_client_id) if d.status == "indexed"]
    else:
        docs = db.query(Document).filter(visible_to(x_client_id), Document.status == "indexed").all()     # what their library shows
    db.commit()                    # release the connection: searching reads files and runs the reranker
    return passage_search.search(docs, q, max(1, min(limit, 25)))
