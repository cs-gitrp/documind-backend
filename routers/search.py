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
    x_client_id: str | None = Header(None),
    db: Session = Depends(get_db)
):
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
        .limit(5)
        .all()
    )

    messages = (
        db.query(Message, ChatSession.document_id)
        .join(ChatSession, Message.session_id == ChatSession.id)
        .filter(ChatSession.client_id == x_client_id, Message.content.ilike(f"%{q}%"))
        .limit(5)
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