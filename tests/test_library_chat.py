"""Chats across documents (the new chat screen): retrieval pools documents, citations name them, scope is kept."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import ChatSession, Document, SessionLocal, init_db
from routers import chat

init_db()
client = TestClient(app)

TEXT = {
    "lease": ["The tenant must give sixty days notice before the lease ends.", "Rent is due on the first of each month."],
    "policy": ["Refunds are issued within fourteen days.", "Notice periods for staff are thirty days."],
}


@pytest.fixture()
def library(monkeypatch):
    owner = str(uuid.uuid4())
    db = SessionLocal()
    ids = {}
    for name in TEXT:
        d = Document(id=str(uuid.uuid4()), filename=f"{name}.pdf", file_type="pdf", status="indexed", client_id=owner)
        db.add(d)
        ids[name] = d.id
    db.commit()
    db.close()
    by_id = {v: k for k, v in ids.items()}
    searched: list = []

    def retrieve(doc_id, query, top_k=5, use_reranker=True, **kw):
        searched.append(by_id[doc_id])
        return [{"chunk": t, "page": i + 1, "chunk_id": i, "rrf_score": 0.5 - i * 0.1} for i, t in enumerate(TEXT[by_id[doc_id]])]

    def rerank(query, cands, top_k):
        for c in cands:
            c["rerank_score"] = 0.9 if "sixty days" in c["chunk"] else 0.2
        return sorted(cands, key=lambda c: -c["rerank_score"])[:top_k]

    seen_prompts: list = []

    def stream(messages, temperature):
        seen_prompts.append(json.dumps(messages))
        yield "The tenant must give sixty days notice [1]."

    monkeypatch.setattr("services.retrieval.retrieve_hybrid", retrieve)
    monkeypatch.setattr("services.retrieval._rerank", rerank)
    monkeypatch.setattr(chat, "stream_response", stream)
    monkeypatch.setattr(chat.web_lookup, "gap", lambda *a, **k: None)
    return {"owner": owner, "ids": ids, "searched": searched, "prompts": seen_prompts}


def _ask(owner, body):
    r = client.post("/api/chat/", json=body, headers={"X-Client-Id": owner})
    assert r.status_code == 200, r.text
    text = r.text
    session_id, sources = text.split("__SESSION_ID__")[1].split("__SOURCES__")
    return text.split("\n⟦trace")[0], session_id, json.loads(sources)


def test_a_new_chat_answers_from_the_whole_library_and_names_each_document(library):
    answer, session_id, sources = _ask(library["owner"], {"query": "How much notice must the tenant give?", "mode": "rag"})
    assert "sixty days" in answer
    assert sorted(set(library["searched"])) == ["lease", "policy"]                    # every document searched
    assert sources[0]["filename"] == "lease.pdf" and sources[0]["doc_id"] == library["ids"]["lease"]
    assert sources[0]["chunk_id"] == 0 and {s["filename"] for s in sources} == {"lease.pdf", "policy.pdf"}
    assert "lease.pdf, page 1" in library["prompts"][0]                               # passages name their document
    listed = {s["id"]: s for s in client.get("/api/chat/sessions", headers={"X-Client-Id": library["owner"]}).json()}
    assert listed[session_id]["document_id"] is None and listed[session_id]["sources"] == "all"


def test_a_chat_can_be_limited_to_chosen_documents_and_remembers_them(library):
    _, session_id, sources = _ask(library["owner"], {"query": "What about refunds?", "document_ids": [library["ids"]["policy"]]})
    assert set(library["searched"]) == {"policy"} and {s["filename"] for s in sources} == {"policy.pdf"}
    library["searched"].clear()
    _ask(library["owner"], {"query": "And notice periods?", "session_id": session_id})                # follow-up
    assert set(library["searched"]) == {"policy"}
    db = SessionLocal()
    try:
        assert json.loads(db.get(ChatSession, session_id).sources) == [library["ids"]["policy"]]
    finally:
        db.close()


def test_other_peoples_documents_are_never_searched(library):
    stranger = str(uuid.uuid4())
    answer, _, sources = _ask(stranger, {"query": "How much notice?", "document_ids": [library["ids"]["lease"]]})
    assert sources == [] and library["searched"] == [] and chat.LIBRARY_EMPTY in answer


def test_an_empty_library_says_so_plainly(library):
    answer, _, sources = _ask(str(uuid.uuid4()), {"query": "How much notice must the tenant give?"})
    assert answer.strip() == chat.LIBRARY_EMPTY and sources == []


def test_single_document_chats_still_require_their_document():
    r = client.post("/api/chat/", json={"query": "hi", "document_id": "missing"}, headers={"X-Client-Id": "x"})
    assert r.status_code == 404
