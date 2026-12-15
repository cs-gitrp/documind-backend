"""R4 live evaluation (services/live_eval.py): yesterday's real answers judged on the server; numbers only."""

import datetime
import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import INDEX_DIR
from main import app
from models.database import ChatSession, Document, LiveScore, Message, SessionLocal, init_db
from services import live_eval

YESTERDAY = datetime.datetime.now(datetime.timezone.utc).date() - datetime.timedelta(days=1)
PASSAGES = ["Northwind's revenue was 48.2 million dollars in Q3 2026.", "Gross margin improved to 72 percent."]


@pytest.fixture(scope="module", autouse=True)
def client():
    init_db()
    return TestClient(app)


def _answer(mode="rag", text="Revenue was 48.2 million dollars [1].", day=YESTERDAY):
    """A chat with one question and answer on `day`, on a document with an index of PASSAGES."""
    db = SessionLocal()
    doc_id, sid, mid = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    (Path(INDEX_DIR) / f"{doc_id}_meta.json").write_text(json.dumps({"chunks": PASSAGES, "pages": [1, 1]}), encoding="utf-8")
    at = datetime.datetime.combine(day, datetime.time(12))
    db.add(Document(id=doc_id, filename="n.txt", file_type="txt", status="indexed", client_id="c"))
    db.add(ChatSession(id=sid, document_id=doc_id, client_id="c", title="q"))
    db.add(Message(id=str(uuid.uuid4()), session_id=sid, role="user", content="What was revenue?", created_at=at))
    db.add(Message(id=mid, session_id=sid, role="assistant", content=text, mode=mode, created_at=at + datetime.timedelta(seconds=5),
                   sources=json.dumps([{"chunk_id": 0, "page": 1, "text": PASSAGES[0][:20]}])))
    db.commit()
    db.close()
    return mid


def _judge(monkeypatch, verdict):
    import services.llm_router as router

    seen = []

    def complete(role, messages, **k):
        seen.append((role, messages[-1]["content"]))
        return json.dumps(verdict), None
    monkeypatch.setattr(router, "complete", complete)
    return seen


def test_yesterdays_answers_are_judged_against_their_full_passages_and_only_numbers_are_kept(monkeypatch):
    good = _answer()
    chatty = _answer(mode="smalltalk", text="Hello!")
    seen = _judge(monkeypatch, {"claims": [{"text": "Revenue was 48.2 million dollars", "cited": [1], "supported": "yes",
                                            "evidence": "revenue was 48.2 million dollars in Q3 2026", "citation_ok": True}],
                                "abstained": False})
    out = live_eval.run(YESTERDAY, sample=100)
    assert out["judged"] >= 1
    role, prompt = seen[0]
    assert role == "judge" and PASSAGES[0] in prompt                   # the full passage, not the 300-char preview
    db = SessionLocal()
    row = db.get(LiveScore, good)
    assert row.groundedness == 1.0 and row.citation_accuracy == 1.0 and row.day == YESTERDAY.isoformat()
    assert db.get(LiveScore, chatty) is None                           # small talk isn't judged
    assert not any(isinstance(getattr(row, c.name), str) and "48.2" in getattr(row, c.name) for c in LiveScore.__table__.columns)
    db.close()
    before = len(seen)
    live_eval.run(YESTERDAY, sample=100)
    assert len(seen) == before                                         # a rerun judges nothing twice


def test_a_claim_whose_quote_is_not_in_the_passages_counts_as_unsupported(monkeypatch):
    mid = _answer(text="Revenue was 48.2 million dollars and doubled [1].")
    _judge(monkeypatch, {"claims": [{"text": "Revenue doubled", "cited": [1], "supported": "yes",
                                     "evidence": "revenue doubled compared with the prior year", "citation_ok": True}],
                         "abstained": False})
    live_eval.run(YESTERDAY, sample=100)
    db = SessionLocal()
    assert db.get(LiveScore, mid).groundedness == 0.0
    db.close()


def test_the_public_summary_has_numbers_and_no_content(client):
    body = client.get("/api/eval/live?days=7").json()
    day = next(d for d in body["by_day"] if d["day"] == YESTERDAY.isoformat())
    assert day["answers"] >= 1 and 0 <= day["groundedness"] <= 1
    assert "48.2" not in json.dumps(body) and "revenue" not in json.dumps(body).lower()


def test_only_the_operator_can_start_a_run(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert client.post("/api/eval/live/run").status_code == 403
    monkeypatch.setenv("ADMIN_TOKEN", "operator-secret")
    assert client.post("/api/eval/live/run", headers={"Authorization": "Bearer wrong"}).status_code == 403
    monkeypatch.setattr(live_eval, "run", lambda *a, **k: None)
    r = client.post("/api/eval/live/run?day=2026-12-01&sample=5", headers={"Authorization": "Bearer operator-secret"})
    assert r.status_code == 202 and r.json()["sample"] == 5 and r.json()["day"] == "2026-12-01" and "to_judge" in r.json()
    assert client.post("/api/eval/live/run?day=yesterday", headers={"Authorization": "Bearer operator-secret"}).status_code == 422
    assert "live_eval" in client.get("/api/features").json()["features"]
