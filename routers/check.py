"""
Check a piece of text against your documents (connectors, "inside the app"): the extension sends the email or draft
on screen, or the part you selected, and gets each claim marked supported, partial, unsupported or not covered,
with the passage that supports it. The same claim checker as answers and the MCP server's verify_answer.

POST /api/check   {text, document_ids?} -> {verdict, counts, claims: [{text, verdict, evidence, source}], passages}
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models.database import Document, get_db
from services import features
from services.access import readable_by
from services.limits import check_and_count

router = APIRouter(prefix="/api/check", tags=["check"])
features.register("check", default=True)       # the extension shows Fact-check only where the server says it can
VERDICT = {"yes": "supported", "partial": "partial", "no": "unsupported", "n/a": "not covered"}


class CheckIn(BaseModel):
    text: str = Field(min_length=20, max_length=8000)
    document_ids: list[str] | None = Field(default=None, max_length=30)


def verdict_for(sup: int, par: int, uns: int) -> str:
    factual = sup + par + uns
    if not factual:
        return "could not check"
    if sup == factual:
        return "fully supported"
    if (sup + 0.5 * par) / factual >= 0.75 and uns <= 1:
        return "mostly supported"
    if sup == 0 and par == 0:
        return "unsupported"
    return "partly supported"


@router.post("")
@router.post("/")
def check_text(body: CheckIn, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    from services import library_search
    from services.claim_check import check_answer

    if not x_client_id:
        raise HTTPException(400, "This browser has no DocuMind id yet; reload the app.")
    check_and_count("answer", x_client_id, request.client.host if request.client else None)
    text = " ".join(body.text.split())
    q = db.query(Document).filter(readable_by(x_client_id), Document.status == "indexed")
    q = q.filter(Document.id.in_(body.document_ids)) if body.document_ids else q.filter(Document.client_id == x_client_id)
    docs = q.order_by(Document.upload_date.desc()).limit(30).all()
    if not docs:
        raise HTTPException(400, "Add a document to your library first; there's nothing to check against yet.")
    chunks = library_search.search(docs, text[:1000], top_k=8)
    raw = check_answer(text, [{"chunk": c["chunk"]} for c in chunks]) if chunks else []
    if raw is None:
        raise HTTPException(503, "The checker is busy right now. Try again in a minute.")
    claims = []
    for c in raw:
        cited = [n for n in c.get("cited") or [] if isinstance(n, int) and 0 < n <= len(chunks)]
        quote = (c.get("evidence") or "").strip() if c.get("evidence_verified") else ""
        # the passage it cites, else the one holding its verified quote (an email or draft cites nothing)
        src = chunks[cited[0] - 1] if cited else next(
            (p for p in chunks if quote and quote[:60].lower() in " ".join(p["chunk"].split()).lower()), None)
        claims.append({"text": str(c.get("text", "")), "verdict": VERDICT.get(c.get("supported"), "unsupported"),
                       "evidence": c.get("evidence") if c.get("evidence_verified") else None,
                       "source": {"doc_id": src["doc_id"], "filename": src["doc_name"], "page": src["page"]} if src else None})
    counts = {k: sum(c["verdict"] == k for c in claims) for k in ("supported", "partial", "unsupported", "not covered")}
    return {"verdict": verdict_for(counts["supported"], counts["partial"], counts["unsupported"]), "counts": counts, "claims": claims,
            "passages": [{"doc_id": c["doc_id"], "filename": c["doc_name"], "page": c["page"], "text": c["chunk"][:300]} for c in chunks]}
