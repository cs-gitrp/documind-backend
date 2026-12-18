"""2.1 notebook: pins (services/pins.py, routers/pins.py) and the report from pins (services/notebook_report.py)."""

import datetime
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import ChatSession, Document, Message, Pin, SessionLocal, init_db
from services import accounts, sources, structured

init_db()
client = TestClient(app)


def _h(owner):
    return {"X-Client-Id": owner}


def _doc(owner, name="policy.txt"):
    with SessionLocal() as db:
        d = Document(id=str(uuid.uuid4()), filename=name, file_type="txt", file_size=10, status="indexed", client_id=owner)
        db.add(d)
        db.commit()
        return d.id


def _answer(owner, question="How much leave?", answer="Employees get 25 days of leave [1]."):
    with SessionLocal() as db:
        s = ChatSession(id=str(uuid.uuid4()), title=question, document_id="", client_id=owner)
        t0 = datetime.datetime(2026, 12, 1, 10, 0)
        q = Message(session_id=s.id, role="user", content=question, created_at=t0)
        a = Message(session_id=s.id, role="assistant", content=answer, created_at=t0 + datetime.timedelta(seconds=5),
                    sources=json.dumps([{"doc_id": "d1", "filename": "Handbook.pdf", "page": "4", "chunk_id": "7",
                                         "text": "Employees receive 25 days of paid leave."}]))
        db.add_all([s, q, a])
        db.commit()
        return a.id


@pytest.fixture
def chunk(monkeypatch):
    monkeypatch.setattr(sources, "chunk", lambda doc_id, chunk_id: {"chunk_id": chunk_id, "page": 3,
                                                                    "text": f"Passage {chunk_id} of the policy.", "span": None})


def test_answers_and_passages_are_copied_into_the_notebook(chunk):
    me = str(uuid.uuid4())
    doc = _doc(me, "Leave policy.txt")
    r = client.post("/api/pins", json={"kind": "answer", "message_id": _answer(me), "note": " key point "}, headers=_h(me))
    assert r.status_code == 200, r.text
    ans = r.json()
    assert ans["question"] == "How much leave?" and "25 days" in ans["text"] and ans["note"] == "key point"
    assert ans["sources"] == [{"doc_id": "d1", "doc_name": "Handbook.pdf", "page": "4", "chunk_id": "7",
                               "text": "Employees receive 25 days of paid leave."}]
    p = client.post("/api/pins", json={"kind": "passage", "doc_id": doc, "chunk_id": 2}, headers=_h(me)).json()
    assert p["text"] == "Passage 2 of the policy." and p["page"] == 3 and p["doc_name"] == "Leave policy.txt"
    again = client.post("/api/pins", json={"kind": "passage", "doc_id": doc, "chunk_id": 2}, headers=_h(me)).json()
    assert again["id"] == p["id"]                                     # pinning twice keeps one pin
    # a set: on Windows both can get the same clock tick
    assert {x["id"] for x in client.get("/api/pins", headers=_h(me)).json()} == {p["id"], ans["id"]}
    edited = client.patch(f"/api/pins/{p['id']}", json={"note": "check this"}, headers=_h(me)).json()
    assert edited["note"] == "check this"
    assert client.delete(f"/api/pins/{p['id']}", headers=_h(me)).status_code == 200
    assert [x["id"] for x in client.get("/api/pins", headers=_h(me)).json()] == [ans["id"]]


def test_other_peoples_answers_documents_and_pins_are_out_of_reach(chunk):
    me, them = str(uuid.uuid4()), str(uuid.uuid4())
    assert client.post("/api/pins", json={"kind": "answer", "message_id": _answer(them)}, headers=_h(me)).status_code == 404
    assert client.post("/api/pins", json={"kind": "passage", "doc_id": _doc(them), "chunk_id": 0}, headers=_h(me)).status_code == 404
    mine = client.post("/api/pins", json={"kind": "passage", "doc_id": _doc(me), "chunk_id": 0}, headers=_h(me)).json()
    assert client.patch(f"/api/pins/{mine['id']}", json={"note": "x"}, headers=_h(them)).status_code == 404
    assert client.delete(f"/api/pins/{mine['id']}", headers=_h(them)).status_code == 404
    assert client.get("/api/pins", headers=_h(them)).json() == []
    assert client.post("/api/pins/report", json={"pin_ids": [mine["id"], mine["id"]]}, headers=_h(them)).status_code == 404
    theirs = client.post("/api/collections", json={"name": "Theirs"}, headers=_h(them)).json()
    r = client.patch(f"/api/pins/{mine['id']}", json={"move": True, "collection_id": theirs["id"]}, headers=_h(me))
    assert r.status_code == 404


def test_collection_notebooks_and_what_happens_when_a_collection_goes(chunk):
    me = str(uuid.uuid4())
    col = client.post("/api/collections", json={"name": "Deal"}, headers=_h(me)).json()
    doc = _doc(me)
    inside = client.post("/api/pins", json={"kind": "passage", "doc_id": doc, "chunk_id": 1, "collection_id": col["id"]},
                         headers=_h(me)).json()
    general = client.post("/api/pins", json={"kind": "passage", "doc_id": doc, "chunk_id": 1}, headers=_h(me)).json()
    assert inside["id"] != general["id"]                             # the same passage can be in two notebooks
    assert [p["id"] for p in client.get(f"/api/pins?collection_id={col['id']}", headers=_h(me)).json()] == [inside["id"]]
    assert [p["id"] for p in client.get("/api/pins?scope=general", headers=_h(me)).json()] == [general["id"]]
    moved = client.patch(f"/api/pins/{general['id']}", json={"move": True, "collection_id": col["id"]}, headers=_h(me)).json()
    assert moved["collection_id"] == col["id"]
    client.delete(f"/api/collections/{col['id']}", headers=_h(me))
    assert {p["collection_id"] for p in client.get("/api/pins", headers=_h(me)).json()} == {None}   # pins stay


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setenv("API_AUTH_SECRET", "test-secret-" + "x" * 40)
    accounts._seen.clear()


def test_signing_in_claims_pins_and_deleting_the_account_removes_them(secret, chunk):
    device, sub = str(uuid.uuid4()), f"github:{uuid.uuid4().int % 10**8}"
    pin = client.post("/api/pins", json={"kind": "passage", "doc_id": _doc(device), "chunk_id": 0}, headers=_h(device)).json()
    token = {"Authorization": f"Bearer {accounts.mint_token(sub)}"}
    moved = client.post("/api/account/claim", headers={**token, "X-Client-Id": device}).json()["moved"]
    assert moved.get("pins") == 1
    assert [p["id"] for p in client.get("/api/pins", headers=token).json()] == [pin["id"]]
    assert client.delete("/api/account", headers=token).status_code == 200
    with SessionLocal() as db:
        assert db.get(Pin, pin["id"]) is None


# ── The report ──

def test_the_report_keeps_only_cited_supported_sentences(chunk, monkeypatch):
    me = str(uuid.uuid4())
    doc = _doc(me, "Leave policy.txt")
    a = client.post("/api/pins", json={"kind": "answer", "message_id": _answer(me), "note": "lead with this"}, headers=_h(me)).json()
    p = client.post("/api/pins", json={"kind": "passage", "doc_id": doc, "chunk_id": 4}, headers=_h(me)).json()
    seen = []

    def model(role, messages, **k):
        seen.append(messages[-1]["content"])
        return json.dumps({"title": "Leave", "sections": [
            {"heading": "Entitlement", "sentences": [
                {"text": "Employees get 25 days of leave [1].", "cites": [1]},
                {"text": "Leave is generous compared with peers.", "cites": []},          # cites nothing: dropped
                {"text": "The policy has a fourth passage.", "cites": [2]}]},
            {"heading": "Empty", "sentences": [{"text": "Made up.", "cites": [9]}]}]}), \
            type("C", (), {"provider": "t", "model": "m"})()
    monkeypatch.setattr(structured, "complete", model)
    monkeypatch.setattr(structured, "verify_statements",
                        lambda items, passages: ["no" if "fourth" in t else "yes" for t, _ in items])
    r = client.post("/api/pins/report", json={"pin_ids": [a["id"], p["id"]]}, headers=_h(me))
    assert r.status_code == 200, r.text
    rep = r.json()
    assert rep["title"] == "Leave" and [s["heading"] for s in rep["sections"]] == ["Entitlement"]
    assert rep["sections"][0]["sentences"] == [{"text": "Employees get 25 days of leave.", "cites": [1], "support": "yes"}]
    assert rep["stats"]["dropped_uncited"] == 2 and rep["stats"]["dropped_unsupported"] == 1 and rep["stats"]["pins_cited"] == 1
    assert "Employees get 25 days of leave. [1]" in rep["markdown"] and "Leave policy.txt, p. 3" in rep["markdown"]
    assert "lead with this" in seen[0] and "Question: How much leave?" in seen[0]
    assert client.post("/api/pins/report", json={"pin_ids": [a["id"]]}, headers=_h(me)).status_code == 400
