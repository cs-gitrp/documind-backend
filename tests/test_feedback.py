"""R1: feedback on answers, quality aggregates, message ids in the stream, and the additive migration."""

import datetime
import json
import os
import re
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from main import app
from models import database
from models.database import ChatSession, Document, Feedback, Message, SessionLocal, init_db
from services import tracing

init_db()
A, B = {"X-Client-Id": "fb-client-a"}, {"X-Client-Id": "fb-client-b"}


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture()
def chat():
    """A session owned by client A: one question, one RAG answer, one agent answer."""
    db = SessionLocal()
    sid = str(uuid.uuid4())
    db.add(ChatSession(id=sid, title="t", document_id="d", client_id=A["X-Client-Id"]))
    now = datetime.datetime.now(datetime.timezone.utc)
    q = Message(id=str(uuid.uuid4()), session_id=sid, role="user", content="What was revenue?", created_at=now)
    a1 = Message(id=str(uuid.uuid4()), session_id=sid, role="assistant", content="48.2 million [1].", mode="rag",
                 trace_id="trace-123", created_at=now + datetime.timedelta(seconds=1))
    a2 = Message(id=str(uuid.uuid4()), session_id=sid, role="assistant", content="It grew.", mode="agent",
                 created_at=now + datetime.timedelta(seconds=2))
    db.add_all([q, a1, a2])
    db.commit()
    ids = {"session": sid, "question": q.id, "rag": a1.id, "agent": a2.id}
    db.close()
    yield ids
    db = SessionLocal()
    db.query(Feedback).filter(Feedback.session_id == sid).delete()
    db.query(Message).filter(Message.session_id == sid).delete()
    db.query(ChatSession).filter(ChatSession.id == sid).delete()
    db.commit()
    db.close()


def test_vote_change_and_remove(client, chat):
    r = client.post("/api/feedback", json={"message_id": chat["rag"], "rating": 1, "reason": "wrong"}, headers=A)
    assert r.status_code == 200 and r.json() == {"message_id": chat["rag"], "rating": 1, "reason": None}  # no reason on 👍
    r = client.post("/api/feedback", json={"message_id": chat["rag"], "rating": -1, "reason": "not_cited",
                                           "comment": "  no source for this  "}, headers=A)
    assert r.json()["rating"] == -1
    db = SessionLocal()
    rows = db.query(Feedback).filter(Feedback.message_id == chat["rag"]).all()
    assert len(rows) == 1 and rows[0].comment == "no source for this" and rows[0].mode == "rag"
    db.close()
    msgs = client.get(f"/api/chat/sessions/{chat['session']}", headers=A).json()
    rag = next(m for m in msgs if m["id"] == chat["rag"])
    assert rag["feedback"] == {"rating": -1, "reason": "not_cited"} and rag["mode"] == "rag"
    assert client.delete(f"/api/feedback/{chat['rag']}", headers=A).status_code == 200
    msgs = client.get(f"/api/chat/sessions/{chat['session']}", headers=A).json()
    assert next(m for m in msgs if m["id"] == chat["rag"])["feedback"] is None


def test_feedback_is_private_and_validated(client, chat):
    assert client.post("/api/feedback", json={"message_id": chat["rag"], "rating": 1}, headers=B).status_code == 404
    assert client.post("/api/feedback", json={"message_id": chat["question"], "rating": 1}, headers=A).status_code == 404
    assert client.post("/api/feedback", json={"message_id": chat["rag"], "rating": 5}, headers=A).status_code == 422
    assert client.post("/api/feedback", json={"message_id": chat["rag"], "rating": -1, "reason": "rude"}, headers=A).status_code == 422
    assert client.post("/api/feedback", json={"message_id": chat["rag"], "rating": 1, "comment": "x" * 501}, headers=A).status_code == 422
    assert client.post("/api/feedback", json={"message_id": chat["rag"], "rating": 1}).status_code == 400


def test_feedback_becomes_a_langfuse_score_on_the_answers_trace(client, chat, monkeypatch):
    scores = []

    class FakeLangfuse:
        def create_score(self, **kw):
            scores.append(kw)

    monkeypatch.setattr(tracing, "langfuse_client", lambda: FakeLangfuse())
    client.post("/api/feedback", json={"message_id": chat["rag"], "rating": -1, "reason": "incomplete", "comment": "missing Q4"}, headers=A)
    assert scores == [{"trace_id": "trace-123", "name": "user_feedback", "value": -1.0, "data_type": "NUMERIC",
                       "comment": "incomplete, missing Q4"}]
    client.post("/api/feedback", json={"message_id": chat["agent"], "rating": 1}, headers=A)   # no trace id: skipped
    assert len(scores) == 1


def test_quality_aggregates_and_own_thumbs_down(client, chat):
    client.post("/api/feedback", json={"message_id": chat["rag"], "rating": -1, "reason": "wrong"}, headers=A)
    client.post("/api/feedback", json={"message_id": chat["agent"], "rating": 1}, headers=A)
    q = client.get("/api/quality", headers=A).json()
    assert q["up"] >= 1 and q["down"] >= 1 and q["reasons"]["wrong"] >= 1
    assert q["by_mode"]["rag"]["down"] >= 1 and q["by_mode"]["agent"]["up"] >= 1
    assert q["daily"] and 0 <= q["satisfaction"] <= 1
    mine = [m for m in q["my_thumbs_down"] if m["message_id"] == chat["rag"]]
    assert mine and mine[0]["question"] == "What was revenue?" and mine[0]["reason"] == "wrong"
    other = client.get("/api/quality", headers=B).json()
    assert all(m["message_id"] != chat["rag"] for m in other["my_thumbs_down"])   # never someone else's text


def test_retention_keeps_ratings_but_drops_comments(client, chat):
    from services import persistence

    client.post("/api/feedback", json={"message_id": chat["rag"], "rating": -1, "reason": "wrong", "comment": "private words"}, headers=A)
    db = SessionLocal()
    s = db.query(ChatSession).filter(ChatSession.id == chat["session"]).first()
    s.updated_at = datetime.datetime(2020, 1, 1)
    db.commit()
    db.close()
    persistence.prune()
    db = SessionLocal()
    row = db.query(Feedback).filter(Feedback.message_id == chat["rag"]).first()
    assert row.rating == -1 and row.reason == "wrong" and row.comment is None
    db.close()


def test_stream_trace_marker_carries_the_answer_id(client):
    db = SessionLocal()
    d = Document(filename="Q3.txt", file_type="txt", status="indexed", client_id=A["X-Client-Id"])
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    body = client.post("/api/chat/", json={"query": "hi", "document_id": doc_id}, headers=A).text
    trace = json.loads(re.search(r"⟦trace (\{.*?\})⟧", body).group(1))
    db = SessionLocal()
    msg = db.query(Message).filter(Message.id == trace["message_id"]).first()
    assert msg.role == "assistant" and msg.mode == "smalltalk"
    db.close()


def test_missing_columns_are_added_to_an_old_database(tmp_path, monkeypatch):
    old = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with old.begin() as c:
        c.execute(text("CREATE TABLE messages (id VARCHAR PRIMARY KEY, session_id VARCHAR NOT NULL, role VARCHAR NOT NULL, "
                       "content TEXT NOT NULL, sources TEXT, created_at DATETIME)"))
        c.execute(text("INSERT INTO messages VALUES ('m1', 's1', 'user', 'hello', NULL, NULL)"))
    monkeypatch.setattr(database, "engine", old)
    database._add_missing_columns()
    cols = {c["name"] for c in inspect(old).get_columns("messages")}
    assert {"mode", "trace_id"} <= cols
    with old.begin() as c:
        assert c.execute(text("SELECT content FROM messages WHERE id='m1'")).scalar() == "hello"   # data kept


@pytest.mark.skipif(not os.environ["DATABASE_URL"].startswith("sqlite"), reason="the review export reads the SQLite file directly")
def test_review_export_writes_thumbs_down_cases(client, chat, tmp_path):
    from evals.review import export as review

    client.post("/api/feedback", json={"message_id": chat["rag"], "rating": -1, "reason": "wrong"}, headers=A)
    client.post("/api/feedback", json={"message_id": chat["agent"], "rating": 1}, headers=A)
    out = tmp_path / "cases.jsonl"
    n = review.export(database.engine.url.database, out)
    cases = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    mine = [c for c in cases if c["message_id"] == chat["rag"]]
    assert n == len(cases) and mine and mine[0]["question"] == "What was revenue?" and mine[0]["reason"] == "wrong"
    assert all(c["message_id"] != chat["agent"] for c in cases)       # thumbs-up not exported
