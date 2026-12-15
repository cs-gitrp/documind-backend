"""Check a piece of text (an email or a draft from the extension) against the library: claims get a verdict and the
passage that supports them; only the caller's documents are used."""

import uuid

from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db

init_db()
client = TestClient(app)


def _doc(owner):
    doc_id = str(uuid.uuid4())
    db = SessionLocal()
    db.add(Document(id=doc_id, filename="lease.pdf", file_type="pdf", status="indexed", client_id=owner))
    db.commit()
    db.close()
    return doc_id


def test_claims_get_verdicts_and_their_passages(monkeypatch):
    owner = str(uuid.uuid4())
    doc_id = _doc(owner)
    _doc(str(uuid.uuid4()))                                    # someone else's: never searched
    seen = {}

    def search(docs, query, top_k=5):
        seen["docs"] = [d.client_id for d in docs]
        return [{"chunk": "The tenant must give sixty days notice before the lease ends.", "doc_id": doc_id,
                 "doc_name": "lease.pdf", "page": 4, "chunk_id": 0}]

    def check(text, passages):
        return [{"text": "Notice is sixty days.", "cited": [], "supported": "yes",
                 "evidence": "The tenant must give sixty days notice", "evidence_verified": True},
                {"text": "Rent rises in April.", "cited": [], "supported": "no", "evidence": "", "evidence_verified": False}]

    monkeypatch.setattr("services.library_search.search", search)
    monkeypatch.setattr("services.claim_check.check_answer", check)
    r = client.post("/api/check", json={"text": "Hi Priya, notice is sixty days and rent rises in April."},
                    headers={"X-Client-Id": owner})
    assert r.status_code == 200, r.text
    d = r.json()
    assert seen["docs"] == [owner]
    assert d["verdict"] == "partly supported" and d["counts"]["supported"] == 1 and d["counts"]["unsupported"] == 1
    assert d["claims"][0]["source"] == {"doc_id": doc_id, "filename": "lease.pdf", "page": 4}
    assert d["claims"][1]["source"] is None and d["claims"][1]["evidence"] is None


def test_an_empty_library_or_short_text_is_refused():
    assert client.post("/api/check", json={"text": "Notice is sixty days, rent rises in April."},
                       headers={"X-Client-Id": str(uuid.uuid4())}).status_code == 400
    assert client.post("/api/check", json={"text": "too short"}, headers={"X-Client-Id": "x"}).status_code == 422
