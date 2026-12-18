"""C1: suggested follow-ups are answerable, deduplicated, cached, private, and never block an answer."""

import datetime
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import ChatSession, Document, Message, SessionLocal, init_db
from services import followups
from services.llm_router import AllProvidersFailed, Candidate

init_db()
H = {"X-Client-Id": "fu-client"}
PASSAGES = [{"chunk": "Revenue was 48.2 million dollars.", "page": 1}]


def _llm(monkeypatch, reply):
    calls = []

    def fake(role, messages, **kw):
        calls.append(role)
        if isinstance(reply, Exception):
            raise reply
        return json.dumps(reply), Candidate("groq", "m")

    import services.llm_router as router
    monkeypatch.setattr(router, "complete", fake)
    return calls


def _retrieval(monkeypatch, scores):
    import services.retrieval as retrieval
    monkeypatch.setattr(retrieval, "retrieve_hybrid", lambda doc, q, top_k=1, rerank_query=None: [{"rerank_score": scores.get(q, 0.0)}])


def test_only_answerable_new_questions_are_kept(monkeypatch):
    calls = _llm(monkeypatch, {"questions": ["What drove growth", "What was revenue?", "Who is the CEO?",
                                             "What drove growth?", "What risks were flagged?", "What is the margin?"]})
    _retrieval(monkeypatch, {"What drove growth": 0.9, "Who is the CEO?": 0.01, "What risks were flagged?": 0.6,
                             "What is the margin?": 0.4})
    out = followups.suggest("What was revenue?", "Revenue was 48.2 million [1].", PASSAGES, "doc")
    # repeat of the question and duplicate removed, unanswerable dropped, "?" added, capped at 3
    assert out == {"kind": "next", "questions": ["What drove growth?", "What risks were flagged?", "What is the margin?"]}
    assert calls == ["rewrite"]


def test_a_refusal_gets_recovery_suggestions_not_a_dead_end(monkeypatch):
    seen = []
    import services.llm_router as router

    def fake(role, messages, **kw):
        seen.append(messages[-1]["content"])
        return json.dumps({"questions": ["What drove growth?"]}), Candidate("groq", "m")

    monkeypatch.setattr(router, "complete", fake)
    _retrieval(monkeypatch, {"What drove growth?": 0.9})
    out = followups.suggest("Who is the CEO?", "I cannot find this information in the provided document.", PASSAGES, "doc")
    assert out == {"kind": "recovery", "questions": ["What drove growth?"]}
    assert "did not answer it" in seen[0]


def test_no_suggestions_without_quota(monkeypatch):
    calls = _llm(monkeypatch, {"questions": ["What drove growth?"]})
    monkeypatch.setattr(followups.quota, "allow_tokens", lambda n, background=False: False)
    assert followups.suggest("q", "Revenue was 48.2 million [1].", PASSAGES, "doc")["questions"] == []
    assert calls == []


def test_model_down_means_no_suggestions_not_an_error(monkeypatch):
    _llm(monkeypatch, AllProvidersFailed("down"))
    assert followups.suggest("q", "Revenue was 48.2 million [1].", PASSAGES, "doc")["questions"] == []


@pytest.fixture()
def answer():
    db = SessionLocal()
    sid = str(uuid.uuid4())
    now = datetime.datetime.now(datetime.timezone.utc)
    if db.get(Document, "doc-1") is None:
        db.add(Document(id="doc-1", filename="q3.pdf", file_type="pdf", status="indexed", client_id=H["X-Client-Id"]))
    db.add(ChatSession(id=sid, title="t", document_id="doc-1", client_id=H["X-Client-Id"]))
    db.add(Message(id=str(uuid.uuid4()), session_id=sid, role="user", content="What was revenue?", created_at=now))
    a = Message(id=str(uuid.uuid4()), session_id=sid, role="assistant", content="48.2 million [1].", mode="rag",
                sources=json.dumps([{"page": 1, "text": "Revenue was 48.2 million dollars."}]),
                created_at=now + datetime.timedelta(seconds=1))
    s = Message(id=str(uuid.uuid4()), session_id=sid, role="assistant", content="Hi!", mode="smalltalk",
                created_at=now + datetime.timedelta(seconds=2))
    db.add_all([a, s])
    db.commit()
    ids = {"answer": a.id, "smalltalk": s.id}
    db.close()
    return ids


def test_endpoint_computes_once_then_serves_from_cache(monkeypatch, answer):
    seen = []

    def fake_suggest(question, ans, passages, doc_id):
        seen.append((question, ans, passages[0]["chunk"], doc_id))
        return {"kind": "next", "questions": ["What drove growth?"]}

    monkeypatch.setattr(followups, "suggest", fake_suggest)
    c = TestClient(app)
    r = c.get(f"/api/chat/messages/{answer['answer']}/followups", headers=H).json()
    assert r["questions"] == ["What drove growth?"]
    assert seen == [("What was revenue?", "48.2 million [1].", "Revenue was 48.2 million dollars.", "doc-1")]
    assert c.get(f"/api/chat/messages/{answer['answer']}/followups", headers=H).json()["questions"] == ["What drove growth?"]
    assert len(seen) == 1                                                  # cached
    assert c.get(f"/api/chat/messages/{answer['smalltalk']}/followups", headers=H).json()["questions"] == []
    assert c.get(f"/api/chat/messages/{answer['answer']}/followups", headers={"X-Client-Id": "other"}).status_code == 404


def test_flag_is_listed_at_startup():
    """Regression: the flag was registered on first use, so /api/features hid the feature from the web app."""
    body = TestClient(app).get("/api/features").json()
    assert body["features"]["followups"] is True and body["features"]["feedback"] is True
