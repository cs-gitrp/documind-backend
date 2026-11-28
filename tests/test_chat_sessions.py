"""
Session ownership: a client can only read, delete or continue its own sessions.
Uses the throwaway SQLite DB from conftest.py; no LLM calls are made.
"""

import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import ChatSession, Message, SessionLocal, init_db


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def owned_session():
    sid = str(uuid.uuid4())
    db = SessionLocal()
    db.add(ChatSession(id=sid, title="t", document_id="doc", client_id="owner"))
    db.add(Message(id=str(uuid.uuid4()), session_id=sid, role="user", content="hello"))
    db.commit()
    db.close()
    return sid


def test_owner_can_read_session(client, owned_session):
    r = client.get(f"/api/chat/sessions/{owned_session}", headers={"X-Client-Id": "owner"})
    assert r.status_code == 200
    assert [m["content"] for m in r.json()] == ["hello"]


@pytest.mark.parametrize("headers", [{"X-Client-Id": "intruder"}, {}])
def test_other_clients_cannot_read_session(client, owned_session, headers):
    r = client.get(f"/api/chat/sessions/{owned_session}", headers=headers)
    assert r.status_code == 404


def test_other_client_cannot_delete_session(client, owned_session):
    r = client.delete(f"/api/chat/sessions/{owned_session}", headers={"X-Client-Id": "intruder"})
    assert r.status_code == 404
    still_there = client.get(f"/api/chat/sessions/{owned_session}", headers={"X-Client-Id": "owner"})
    assert still_there.status_code == 200


def test_owner_can_delete_session(client, owned_session):
    r = client.delete(f"/api/chat/sessions/{owned_session}", headers={"X-Client-Id": "owner"})
    assert r.status_code == 200
    gone = client.get(f"/api/chat/sessions/{owned_session}", headers={"X-Client-Id": "owner"})
    assert gone.status_code == 404


def test_other_client_cannot_continue_session(client, owned_session):
    r = client.post(
        "/api/chat/",
        json={"query": "hi", "document_id": "doc", "session_id": owned_session, "mode": "agent"},
        headers={"X-Client-Id": "intruder"},
    )
    assert r.status_code == 404


def test_search_only_returns_own_data(client):
    sid = str(uuid.uuid4())
    db = SessionLocal()
    db.add(ChatSession(id=sid, title="quarterly revenue chat", document_id="doc", client_id="owner"))
    db.add(Message(id=str(uuid.uuid4()), session_id=sid, role="user", content="what was quarterly revenue"))
    db.commit()
    db.close()

    mine = client.get("/api/search/", params={"q": "quarterly"}, headers={"X-Client-Id": "owner"}).json()
    theirs = client.get("/api/search/", params={"q": "quarterly"}, headers={"X-Client-Id": "intruder"}).json()
    anonymous = client.get("/api/search/", params={"q": "quarterly"}).json()

    assert [s["id"] for s in mine["sessions"]] == [sid]
    assert mine["messages"]
    for leaked in (theirs, anonymous):
        assert leaked == {"documents": [], "sessions": [], "messages": []}


def test_benchmark_endpoint_serves_committed_results(client):
    r = client.get("/api/eval/benchmark")
    assert r.status_code == 200
    body = r.json()
    assert body["production_config"] in body["configs"]
    assert body["n_questions"] + body["n_unanswerable"] == len(body["questions"])
    assert all("hit@5" in c for c in body["configs"].values())
