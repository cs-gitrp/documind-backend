"""2.1 global search (routers/search.py /passages, services/passage_search.py): scoped, cited, no LLM."""

import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import passage_search

init_db()
client = TestClient(app)
LONG = ("Background on the company and its many divisions. " * 12) + "The notice period for the tenant is sixty days. " + "More text. " * 20


@pytest.fixture()
def lib(monkeypatch):
    me, them = str(uuid.uuid4()), str(uuid.uuid4())
    db = SessionLocal()
    ids = {}
    for owner, name in ((me, "lease"), (me, "policy"), (them, "secret")):
        d = Document(id=str(uuid.uuid4()), filename=f"{name}.pdf", file_type="pdf", status="indexed", client_id=owner)
        db.add(d)
        ids[name] = d.id
    db.commit()
    db.close()
    by_id = {v: k for k, v in ids.items()}
    searched = []

    def retrieve(doc_id, query, top_k=5, use_reranker=True, **kw):
        searched.append(by_id[doc_id])
        return [{"chunk": LONG if by_id[doc_id] == "lease" else "Refunds within fourteen days.", "page": 3, "chunk_id": 7,
                 "rrf_score": 0.4}]

    def rerank(query, cands, top_k):
        for c in cands:
            c["rerank_score"] = 0.95 if "sixty" in c["chunk"] else 0.1
        return sorted(cands, key=lambda c: -c["rerank_score"])[:top_k]

    monkeypatch.setattr("services.retrieval.retrieve_hybrid", retrieve)
    monkeypatch.setattr("services.retrieval._rerank", rerank)
    return {"me": me, "them": them, "ids": ids, "searched": searched}


def _search(owner, **params):
    r = client.get("/api/search/passages", params=params, headers={"X-Client-Id": owner})
    return r


def test_the_library_search_finds_passages_in_the_callers_documents_only(lib):
    body = _search(lib["me"], q="tenant notice period").json()
    assert set(lib["searched"]) == {"lease", "policy"}                       # never someone else's document
    top = body["results"][0]
    assert top["doc_name"] == "lease.pdf" and top["page"] == 3 and top["chunk_id"] == 7 and top["score"] == 0.95
    assert "sixty days" in top["snippet"] and top["snippet"].startswith("… ") and len(top["snippet"]) < 340
    assert body["searched"] == 2 and body["ms"] >= 0


def test_a_collection_search_covers_its_documents_and_other_peoples_collections_are_404(lib):
    cid = client.post("/api/collections", json={"name": "Leases", "document_ids": [lib["ids"]["lease"]]},
                      headers={"X-Client-Id": lib["me"]}).json()["id"]
    body = _search(lib["me"], q="notice", collection_id=cid).json()
    assert lib["searched"] == ["lease"] and body["searched"] == 1
    assert _search(lib["them"], q="notice", collection_id=cid).status_code == 404
    assert _search(lib["me"], q="   ").json()["results"] == []


def test_snippets_keep_short_passages_whole():
    assert passage_search._snippet("Rent is due monthly.", "rent") == "Rent is due monthly."
