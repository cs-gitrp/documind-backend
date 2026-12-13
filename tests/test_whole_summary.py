"""'Give me the main points' of one document: passages from end to end, not its five best search matches."""

import json
import os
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
