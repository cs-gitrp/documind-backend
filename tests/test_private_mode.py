"""Private mode (routers/private.py): the prompt and sources come back; no model is called and nothing is saved."""

import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import ChatSession, Document, Message, SessionLocal, init_db

init_db()
client = TestClient(app)

PASSAGES = [
    # numpy scores, as the reranker returns them (they once broke the JSON response)
    {"chunk_id": 3, "page": 2, "chunk": "Rent is due on the 5th of each month.", "rrf_score": 0.03, "rerank_score": np.float32(0.92)},
    {"chunk_id": 7, "page": 4, "chunk": "Pets need written consent.", "rrf_score": 0.02, "rerank_score": 0.40},
]


@pytest.fixture
def owner_doc(monkeypatch):
    from services import llm_router, retrieval

    owner, doc_id = f"web-{uuid.uuid4()}", str(uuid.uuid4())
    db = SessionLocal()
    db.add(Document(id=doc_id, filename="lease.pdf", file_type="pdf", file_size=1, status="indexed", client_id=owner))
    db.commit()
    db.close()
    monkeypatch.setattr(retrieval, "retrieve_hybrid", lambda d, q, top_k=5, **k: [dict(p) for p in PASSAGES])
    monkeypatch.setattr(llm_router, "complete", lambda *a, **k: pytest.fail("private mode must not call a model"))
    monkeypatch.setattr(llm_router, "stream", lambda *a, **k: pytest.fail("private mode must not call a model"), raising=False)
    return owner, doc_id


def counts():
    db = SessionLocal()
    try:
        return db.query(ChatSession).count(), db.query(Message).count()
    finally:
        db.close()


def test_returns_the_hardened_prompt_and_sources_without_saving(owner_doc):
    owner, doc_id = owner_doc
    before = counts()
    r = client.post("/api/private/context", json={"query": "when is rent due?", "document_id": doc_id},
                    headers={"X-Client-Id": owner}).json()
    assert r["messages"][0]["role"] == "system" and r["messages"][-1]["role"] == "user"
    joined = "\n".join(m["content"] for m in r["messages"])
    assert "Rent is due on the 5th" in joined and "when is rent due?" in joined
    assert [s["chunk_id"] for s in r["sources"]] == [3, 7] and r["sources"][0]["rerank_score"] == 0.92
    assert counts() == before                                           # no session, no message


def test_someone_elses_document_is_not_found(owner_doc):
    _, doc_id = owner_doc
    r = client.post("/api/private/context", json={"query": "rent?", "document_id": doc_id}, headers={"X-Client-Id": "web-other"})
    assert r.status_code == 404


def test_library_question_with_no_passages_returns_no_prompt(owner_doc, monkeypatch):
    owner, _ = owner_doc
    from services import library_search

    monkeypatch.setattr(library_search, "search", lambda docs, q, top_k=5, **k: [])
    r = client.post("/api/private/context", json={"query": "capital of Peru?"}, headers={"X-Client-Id": owner}).json()
    assert r == {"messages": None, "sources": []}


def test_a_weak_match_is_left_for_the_model_to_judge(owner_doc, monkeypatch):
    """11 Dec: a low rerank score alone hid the answers to most broad questions."""
    owner, _ = owner_doc
    from services import library_search

    monkeypatch.setattr(library_search, "search", lambda docs, q, top_k=5, **k: [
        {**PASSAGES[0], "rerank_score": 0.01, "doc_id": "x", "doc_name": "lease.pdf"}])
    r = client.post("/api/private/context", json={"query": "what do I have to do?"}, headers={"X-Client-Id": owner}).json()
    assert len(r["sources"]) == 1 and PASSAGES[0]["chunk"] in r["messages"][-1]["content"]


def test_library_sources_name_their_document(owner_doc, monkeypatch):
    owner, doc_id = owner_doc
    from services import library_search

    monkeypatch.setattr(library_search, "search", lambda docs, q, top_k=5, **k: [
        {**p, "doc_id": doc_id, "doc_name": "lease.pdf"} for p in PASSAGES])
    r = client.post("/api/private/context", json={"query": "rent?"}, headers={"X-Client-Id": owner}).json()
    assert r["sources"][0]["doc_id"] == doc_id and r["sources"][0]["filename"] == "lease.pdf"


def test_a_collection_question_searches_only_that_collection(owner_doc, monkeypatch):
    from models.database import Collection, CollectionDocument
    from services import library_search

    owner, doc_id = owner_doc
    cid, other = str(uuid.uuid4()), str(uuid.uuid4())
    with SessionLocal() as db:
        db.add(Document(id=other, filename="other.pdf", file_type="pdf", file_size=1, status="indexed", client_id=owner))
        db.add(Collection(id=cid, client_id=owner, name="Flat"))
        db.add(CollectionDocument(collection_id=cid, document_id=doc_id))
        db.commit()
    seen = []
    monkeypatch.setattr(library_search, "search", lambda docs, q, top_k=5, **k: seen.append([d.filename for d in docs]) or [])
    ask = lambda who: client.post("/api/private/context", json={"query": "rent?", "collection_id": cid}, headers={"X-Client-Id": who}).status_code  # noqa: E731
    assert ask(owner) == 200 and seen == [["lease.pdf"]]
    assert ask("web-stranger") == 404 and len(seen) == 1
