"""D3: Markdown export and share links (private to create/revoke, public to read, guarded, revocable)."""

import datetime
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import ChatSession, Document, Message, SessionLocal, ShareLink, init_db

init_db()
A, B = {"X-Client-Id": "share-a"}, {"X-Client-Id": "share-b"}


@pytest.fixture()
def chat():
    db = SessionLocal()
    doc = Document(filename="Q3 review.pdf", file_type="pdf", status="indexed", client_id=A["X-Client-Id"], page_count=3)
    db.add(doc)
    db.commit()
    sid = str(uuid.uuid4())
    now = datetime.datetime.now(datetime.timezone.utc)
    db.add(ChatSession(id=sid, title="What was revenue?", document_id=doc.id, client_id=A["X-Client-Id"]))
    db.add(Message(id=str(uuid.uuid4()), session_id=sid, role="user", content="What was\nrevenue?", created_at=now))
    db.add(Message(id=str(uuid.uuid4()), session_id=sid, role="assistant", mode="rag",
                   content="Revenue was 48.2 million [1]. See https://evil.example/steal for more.\n⟦trace {}⟧",
                   sources=json.dumps([{"page": 2, "chunk_id": 4, "text": "Revenue was 48.2 million dollars.", "rerank_score": 0.9}]),
                   created_at=now + datetime.timedelta(seconds=1)))
    db.commit()
    db.close()
    return sid


def test_markdown_export_is_cited_clean_and_private(chat):
    c = TestClient(app)
    r = c.get(f"/api/export/{chat}.md", headers=A)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/markdown")
    assert 'filename="What-was-revenue.md"' in r.headers["content-disposition"]
    md = r.text
    assert "# What was revenue?" in md and "## What was revenue?" in md          # multi-line question kept on one line
    assert "Revenue was 48.2 million [1]." in md
    assert "1. Page 2: \u201cRevenue was 48.2 million dollars.\u201d" in md
    assert "⟦" not in md and "evil.example" not in md                           # markers stripped, guard re-applied
    assert c.get(f"/api/export/{chat}.md", headers=B).status_code == 404


def test_share_link_lifecycle(chat):
    c = TestClient(app)
    assert c.get(f"/api/share?session_id={chat}", headers=A).json() is None
    link = c.post("/api/share", json={"session_id": chat}, headers=A).json()
    assert link["path"] == f"/share/{link['id']}" and len(link["id"]) >= 22          # 128-bit token
    assert link["created_at"].endswith("Z") and "+" not in link["created_at"]           # a fresh row: one "Z" (9 Dec bug)
    assert c.post("/api/share", json={"session_id": chat}, headers=A).json()["id"] == link["id"]   # reused
    assert c.get(f"/api/share?session_id={chat}", headers=A).json()["id"] == link["id"]

    view = c.get(f"/api/share/{link['id']}").json()                               # public: no client id
    assert view["title"] == "What was revenue?" and view["document"]["filename"] == "Q3 review.pdf"
    answer = view["messages"][1]
    assert answer["sources"][0]["page"] == 2 and "evil.example" not in answer["content"] and "⟦" not in answer["content"]

    assert c.post("/api/share", json={"session_id": chat}, headers=B).status_code == 404     # not the owner
    assert c.delete(f"/api/share/{link['id']}", headers=B).status_code == 404
    assert c.delete(f"/api/share/{link['id']}", headers=A).status_code == 200
    assert c.get(f"/api/share/{link['id']}").status_code == 404                    # revoked at once
    assert c.get("/api/share/not-a-real-id").status_code == 404


def test_deleting_or_pruning_the_chat_revokes_its_link(chat):
    from services import persistence

    c = TestClient(app)
    link = c.post("/api/share", json={"session_id": chat}, headers=A).json()
    c.delete(f"/api/chat/sessions/{chat}", headers=A)
    assert c.get(f"/api/share/{link['id']}").status_code == 404
    db = SessionLocal()
    assert db.query(ShareLink).filter(ShareLink.id == link["id"]).count() == 0
    sid = str(uuid.uuid4())
    db.add(ChatSession(id=sid, title="old", document_id="d", client_id=A["X-Client-Id"], updated_at=datetime.datetime(2020, 1, 1)))
    db.add(ShareLink(id="old-link-token-123456", session_id=sid, client_id=A["X-Client-Id"]))
    db.commit()
    db.close()
    persistence.prune()
    assert c.get("/api/share/old-link-token-123456").status_code == 404


def test_browsers_can_read_the_export_file_name(chat):
    """CORS must expose Content-Disposition, or the web app can't name the downloaded file."""
    r = TestClient(app).get(f"/api/export/{chat}.md", headers={**A, "Origin": "http://localhost:3000"})
    assert "content-disposition" in r.headers.get("access-control-expose-headers", "").lower()
