"""
Private mode (TRD §6 S4+): the answer is written by a model running in the browser (WebLLM on WebGPU), so no
outside AI service (Groq, Gemini, OpenRouter) sees the question or the answer.

POST /api/private/context  {query, document_id | document_ids}  ->  {messages, sources}
  The same search and the same injection-hardened prompt as a normal chat (services/llm.build_messages), returned
  instead of sent to a model. Nothing is saved: no session, no message, no trace input. No model is called on the
  way either: no HyDE draft, no follow-up rewrite, no translation of Hindi questions (those use an outside model),
  so the question is searched exactly as typed.

DocuMind's own server still sees the question, because it searches the documents; the web app says so plainly.
"""

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models.database import Document, get_db
from services import features
from services.access import readable_by
from services.demo import visible_to
from services.injection import passage_flags
from services.limits import check_and_count

router = APIRouter(prefix="/api/private", tags=["private"])
features.register("private_mode", default=True)

TOP_K = 5


class ContextRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    document_id: str | None = None
    document_ids: list[str] | None = None
    collection_id: str | None = None       # 2.1: only this collection's documents


@router.post("/context")
def context(req: ContextRequest, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    from services import date_passages, library_search, rag_settings
    from services.llm import build_messages
    from services.retrieval import retrieve_hybrid

    if not features.enabled("private_mode"):
        raise HTTPException(404, "Private mode is off on this server.")
    check_and_count("answer", x_client_id, request.client.host if request.client else None)
    docs = db.query(Document).filter(readable_by(x_client_id), Document.status == "indexed")
    if req.document_id:
        doc = docs.filter(Document.id == req.document_id).first()
        if doc is None:
            raise HTTPException(404, "Document not found.")
        try:
            chunks = [{**c, "doc_id": doc.id, "doc_name": doc.filename} for c in retrieve_hybrid(doc.id, req.query, top_k=TOP_K)]
        except FileNotFoundError:
            raise HTTPException(404, "Document index not found. Please re-upload.") from None
        library = dated = False
    else:
        if req.collection_id:
            from services import access, collections

            if access.find(db, req.collection_id, x_client_id)[0] is None:
                raise HTTPException(404, "Collection not found")
            chosen = [d for d in collections.documents(db, req.collection_id, x_client_id) if d.status == "indexed"]
        elif req.document_ids:
            chosen = docs.filter(Document.id.in_(req.document_ids)).all()
        else:                                        # the whole library: this person's own (and samples), never a teammate's
            chosen = db.query(Document).filter(visible_to(x_client_id), Document.status == "indexed").all()
        # a weak match is sent too: the model in the browser reads it and says if it isn't there. The reranker's score
        # alone used to decide, and it hid the answers to most broad questions (services/library_search.py).
        found = library_search.gather(chosen, req.query, top_k=TOP_K)
        chunks, library, dated = found.chunks, True, found.dated
    response_mode = rag_settings.effective(db, x_client_id)["response_mode"]
    db.commit()
    if not chunks:
        return {"messages": None, "sources": []}
    asked = req.query + (date_passages.note(req.query) if dated else "")
    messages, _ = build_messages(asked, chunks, response_mode)
    sources = [
        {
            # float()/int(): the reranker's scores are numpy float32, which the JSON encoder refuses
            "chunk_id": int(c["chunk_id"]), "page": int(c["page"]),
            "score": round(float(c.get("rerank_score", c.get("rrf_score", 0))), 4),
            "rrf_score": round(float(c.get("rrf_score", 0)), 4), "rerank_score": round(float(c.get("rerank_score", 0)), 4),
            "text": c["chunk"][:300], **passage_flags(c["chunk"]),
            **({"kind": c["kind"]} if c.get("kind") else {}),
            **({"doc_id": c["doc_id"], "filename": c["doc_name"]} if library else {}),
        }
        for c in chunks
    ]
    return {"messages": messages, "sources": sources}
