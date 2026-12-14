"""'Give me the main points' of one document: passages from end to end, not its five best search matches."""

import json
import os
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from config import INDEX_DIR
from main import app
from models.database import Document, SessionLocal, init_db
from routers import chat
from services import routing

init_db()
client = TestClient(app)


@pytest.mark.parametrize("q,whole", [("Give me the main points.", True), ("Summarise this", True), ("tl;dr", True),
                                     ("Give me the main points of section 3", False), ("What is it?", False),
                                     ("What are the key dates?", False), ("What is the rent?", False)])
def test_a_summary_of_the_whole_document_is_recognised(q, whole):
    assert routing.whole_summary(q) is whole


def _ask(owner, q, doc_id):
    r = client.post("/api/chat/", json={"query": q, "mode": "rag", "document_id": doc_id}, headers={"X-Client-Id": owner})
    assert r.status_code == 200, r.text
    return json.loads(r.text.split("__SOURCES__")[1])


def test_the_main_points_of_one_document_come_from_end_to_end(monkeypatch):
    # its five best search matches were five stray passages: the article's religious symbolism, for "the main points"
    owner, doc_id = f"web-{uuid.uuid4()}", str(uuid.uuid4())
    parts = [f"Section {i} says thing number {i}." for i in range(30)]
    with SessionLocal() as db:
        db.add(Document(id=doc_id, filename="Fig.txt", file_type="txt", page_count=1, status="indexed", client_id=owner))
        db.commit()
    with open(os.path.join(INDEX_DIR, f"{doc_id}_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"chunks": parts, "pages": [1] * 30}, f)
    stray = [{"chunk": parts[17], "page": 1, "chunk_id": 17, "rerank_score": 0.2}]
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: stray)
    monkeypatch.setattr(chat, "stream_response", lambda messages, temperature: iter(["Thing one [1]."]))
    monkeypatch.setattr(chat.web_lookup, "gap", lambda *a, **k: None)
    ids = [s["chunk_id"] for s in _ask(owner, "Give me the main points.", doc_id)]
    assert len(ids) == chat.OVERVIEW_PASSAGES and ids[0] == 0 and ids[-1] >= 27
    ids = [s["chunk_id"] for s in _ask(owner, "What does section 17 say?", doc_id)]
    assert ids == [17]                                                    # a real question still searches


@pytest.mark.parametrize("question,typed,whole", [
    ("What are the main points of the NIST AI Risk Management Framework?", "Give me the main points.", True),   # a follow-up's rewrite
    ("Summarise the lease.", "Summarise this", True),
    ("What are the main points of the previous answer?", "give me the main points of that", False),               # about the last answer
    ("Summarise what you said about rent.", "summarise what you just said", False),
    ("What are the main points of section 3?", "main points of section 3", False),
    ("What is the notice period?", "and the notice period?", False),
])
def test_a_follow_up_asking_for_the_main_points_still_means_the_whole_document(question, typed, whole):
    assert routing.whole_summary_turn(question, typed) is whole


def test_the_main_points_asked_as_a_follow_up_come_from_end_to_end(monkeypatch):
    # live, 14 Dec: as a follow-up the rewrite named the document ("...of the NIST AI RMF?") and five matches were used

    from services.llm_router import complete as real_complete

    owner, doc_id = f"web-{uuid.uuid4()}", str(uuid.uuid4())
    parts = [f"Section {i} says thing number {i}." for i in range(30)]
    with SessionLocal() as db:
        db.add(Document(id=doc_id, filename="Fig.txt", file_type="txt", page_count=1, status="indexed", client_id=owner))
        db.commit()
    with open(os.path.join(INDEX_DIR, f"{doc_id}_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"chunks": parts, "pages": [1] * 30}, f)
    stray = [{"chunk": parts[17], "page": 1, "chunk_id": 17, "rerank_score": 0.2}]
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: stray)
    monkeypatch.setattr(chat, "stream_response", lambda messages, temperature: iter(["Thing one [1]."]))
    monkeypatch.setattr(chat.web_lookup, "gap", lambda *a, **k: None)
    rewrites = {"Give me the main points.": "What are the main points of the Fig document?",
                "give me the main points of that": "What are the main points of the previous answer about section 17?"}

    def complete(role, messages, **k):
        if role == "rewrite":                       # the follow-up rewrite, as the model writes it
            typed = re.search(r"Latest message: (.*)", messages[-1]["content"]).group(1).strip()
            return json.dumps({"question": rewrites.get(typed, typed)}), None
        return real_complete(role, messages, **k)
    monkeypatch.setattr("services.llm_router.complete", complete)
    r = client.post("/api/chat/", json={"query": "What does section 17 say?", "mode": "rag", "document_id": doc_id},
                    headers={"X-Client-Id": owner})
    sid = r.text.split("__SESSION_ID__")[1].split("__SOURCES__")[0]

    def follow(q):
        r = client.post("/api/chat/", json={"query": q, "mode": "rag", "document_id": doc_id, "session_id": sid},
                        headers={"X-Client-Id": owner})
        assert r.status_code == 200, r.text
        return [s["chunk_id"] for s in json.loads(r.text.split("__SOURCES__")[1])]
    ids = follow("Give me the main points.")
    assert len(ids) == chat.OVERVIEW_PASSAGES and ids[0] == 0 and ids[-1] >= 27
    assert follow("give me the main points of that") == [17]              # about the last answer: searched as before
