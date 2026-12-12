"""
Shared demo documents, fair-use limits, and the data mirror (persistence) — offline.
The Hugging Face API is faked; the database is conftest's throwaway SQLite.
"""

import datetime
import io
import os
import uuid
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from config import INDEX_DIR, UPLOAD_DIR
from main import app
from models.database import ChatSession, Document, Message, SessionLocal, init_db
from services import limits, persistence
from services.demo import DEMO_CLIENT


@pytest.fixture(scope="module")
def client():
    # No `with`: the app's lifespan (MCP session manager, background jobs) isn't needed here,
    # and the MCP SDK allows its session manager to start only once per process.
    init_db()
    return TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def _cleanup():
    """The test database is shared across modules: don't leave demo documents for other tests."""
    yield
    db = SessionLocal()
    try:
        db.query(Document).filter(Document.client_id == DEMO_CLIENT).delete()
        db.commit()
    finally:
        db.close()


def _doc(client_id, *, status="indexed", age_days=0, name=None):
    doc_id = str(uuid.uuid4())
    db = SessionLocal()
    db.add(Document(id=doc_id, filename=name or f"{doc_id[:6]}.txt", file_type="txt", status=status, client_id=client_id,
                    file_size=10, upload_date=datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=age_days)))
    db.commit()
    db.close()
    return doc_id


# ── Demo documents ────────────────────────────────────────────────────────

def test_demo_documents_are_listed_for_everyone_after_own_documents(client):
    demo = _doc(DEMO_CLIENT, name="Shared demo.pdf")
    mine = _doc("visitor-a")
    docs = client.get("/api/documents/", headers={"X-Client-Id": "visitor-a"}).json()
    ids = [d["id"] for d in docs]
    assert mine in ids and demo in ids and ids.index(mine) < ids.index(demo)
    assert next(d for d in docs if d["id"] == demo)["demo"] is True
    others = [d["id"] for d in client.get("/api/documents/", headers={"X-Client-Id": "visitor-b"}).json()]
    assert demo in others and mine not in others


def test_demo_documents_are_read_only(client):
    demo = _doc(DEMO_CLIENT)
    h = {"X-Client-Id": "visitor-a"}
    assert client.patch(f"/api/documents/{demo}", json={"filename": "x"}, headers=h).status_code == 404
    assert client.delete(f"/api/documents/{demo}", headers=h).status_code == 404


def test_only_the_owner_can_rename(client):
    doc = _doc("owner-1")
    assert client.patch(f"/api/documents/{doc}", json={"filename": "x"}, headers={"X-Client-Id": "intruder"}).status_code == 404
    assert client.patch(f"/api/documents/{doc}", json={"filename": "renamed.txt"}, headers={"X-Client-Id": "owner-1"}).status_code == 200


def test_cannot_chat_with_someone_elses_document(client):
    doc = _doc("owner-2")
    r = client.post("/api/chat/", json={"query": "hi", "document_id": doc}, headers={"X-Client-Id": "intruder"})
    assert r.status_code == 404


# ── Limits ────────────────────────────────────────────────────────────────

@pytest.fixture
def limits_on(monkeypatch):
    monkeypatch.setenv("LIMITS_ENABLED", "1")
    monkeypatch.setenv("LIMIT_ANSWER_PER_CLIENT", "2")
    monkeypatch.setenv("LIMIT_ANSWER_PER_IP", "3")


def test_daily_limit_per_client_and_per_ip(limits_on):
    cid = f"c-{uuid.uuid4()}"
    limits.check_and_count("answer", cid, "10.0.0.1")
    limits.check_and_count("answer", cid, "10.0.0.1")
    with pytest.raises(HTTPException) as e:
        limits.check_and_count("answer", cid, "10.0.0.1")
    assert e.value.status_code == 429 and "Daily demo limit" in e.value.detail
    # A different browser on the same IP has one left before the IP cap (3) is hit.
    limits.check_and_count("answer", f"c-{uuid.uuid4()}", "10.0.0.1")
    with pytest.raises(HTTPException):
        limits.check_and_count("answer", f"c-{uuid.uuid4()}", "10.0.0.1")
    assert limits.usage("answer", cid) == {"used": 2, "limit": 2}


def test_limits_reset_on_a_new_day(limits_on, monkeypatch):
    cid = f"c-{uuid.uuid4()}"
    monkeypatch.setattr(limits, "_today", lambda: "2026-01-01")
    limits.check_and_count("answer", cid, None)
    limits.check_and_count("answer", cid, None)
    monkeypatch.setattr(limits, "_today", lambda: "2026-01-02")
    limits.check_and_count("answer", cid, None)   # fresh day, no error


def test_upload_size_and_daily_upload_limits(client, limits_on, monkeypatch):
    monkeypatch.setenv("LIMIT_UPLOAD_PER_CLIENT", "1")
    monkeypatch.setattr("routers.documents.process_document", lambda *a: None)   # no real ingestion
    h = {"X-Client-Id": f"up-{uuid.uuid4()}"}
    big = io.BytesIO(b"x" * (25 * 1024 * 1024 + 1))
    assert client.post("/api/documents/upload", files={"file": ("big.txt", big)}, headers=h).status_code == 413
    ok = client.post("/api/documents/upload", files={"file": ("a.txt", io.BytesIO(b"hello"))}, headers=h)
    assert ok.status_code == 200
    again = client.post("/api/documents/upload", files={"file": ("b.txt", io.BytesIO(b"hello"))}, headers=h)
    assert again.status_code == 429


# ── Persistence ───────────────────────────────────────────────────────────

class FakeHf:
    def __init__(self):
        self.commits = []

    def create_commit(self, repo_id, operations, repo_type, commit_message):
        self.commits.append(sorted((type(o).__name__, o.path_in_repo) for o in operations))

    def super_squash_history(self, *a, **k):
        self.commits.append("squash")


@pytest.fixture
def mirror(monkeypatch):
    fake = FakeHf()
    monkeypatch.setenv("HF_DATA_REPO", "me/data")
    monkeypatch.setenv("HF_DATA_TOKEN", "t")
    monkeypatch.setattr(persistence, "_api", lambda: fake)
    persistence._synced.clear()
    init_db()
    return fake


@pytest.mark.skipif(not os.environ["DATABASE_URL"].startswith("sqlite"), reason="dataset snapshots copy the SQLite file; off on other databases by design")
def test_sync_commits_only_changes_and_propagates_deletions(mirror):
    f = Path(UPLOAD_DIR) / "persist-test.txt"
    f.write_text("one")
    assert persistence.sync() > 0
    first = mirror.commits[-1]
    assert ("CommitOperationAdd", "uploads/persist-test.txt") in first and ("CommitOperationAdd", "documind.db") in first
    assert persistence.sync() == 0                      # nothing changed, nothing sent
    f.unlink()
    persistence.sync()
    assert ("CommitOperationDelete", "uploads/persist-test.txt") in mirror.commits[-1]


def test_prune_removes_expired_visitor_data_but_keeps_demo(mirror):
    old = _doc("visitor-old", age_days=8)
    fresh = _doc("visitor-new", age_days=1)
    demo_old = _doc(DEMO_CLIENT, age_days=30)
    Path(INDEX_DIR, f"{old}.index").write_text("x")
    db = SessionLocal()
    sid = str(uuid.uuid4())
    stale = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=9)
    db.add(ChatSession(id=sid, title="t", document_id=old, client_id="visitor-old", updated_at=stale))
    db.add(Message(id=str(uuid.uuid4()), session_id=sid, role="user", content="q"))
    db.commit()
    db.close()

    result = persistence.prune()
    assert result["documents"] >= 1 and result["sessions"] >= 1
    db = SessionLocal()
    try:
        assert db.get(Document, old) is None and db.get(Document, fresh) is not None and db.get(Document, demo_old) is not None
        assert db.query(Message).filter(Message.session_id == sid).count() == 0
    finally:
        db.close()
    assert not Path(INDEX_DIR, f"{old}.index").exists()


def test_interrupted_uploads_are_marked_failed_but_demo_rebuilds(mirror):
    stuck = _doc("visitor-x", status="processing")
    demo_stuck = _doc(DEMO_CLIENT, status="processing")
    assert persistence.recover_interrupted() >= 1
    db = SessionLocal()
    try:
        assert db.get(Document, stuck).status == "failed"
        assert db.get(Document, demo_stuck).status == "processing"   # demo.seed() rebuilds it
    finally:
        db.close()


def test_everything_is_a_no_op_without_the_mirror_settings(monkeypatch):
    monkeypatch.setenv("HF_DATA_REPO", "")
    assert persistence.restore() is False and persistence.sync() == 0


def test_demo_lfs_pointer_is_fetched_from_the_space(tmp_path, monkeypatch):
    from services import demo

    real = demo.CORPUS / "northwind-q3-2026.txt"
    assert demo._real_file(real) == real                      # a real file is used as-is
    pointer = demo.CORPUS / "_pointer_test.pdf"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 10\n")
    try:
        monkeypatch.delenv("SPACE_ID", raising=False)
        with pytest.raises(FileNotFoundError):
            demo._real_file(pointer)
        fetched = tmp_path / "real.pdf"
        fetched.write_bytes(b"%PDF-1.6")
        calls = []
        monkeypatch.setenv("SPACE_ID", "me/space")
        monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: calls.append((a, k)) or str(fetched))
        assert demo._real_file(pointer) == fetched
        assert calls[0][0] == ("me/space", "evals/benchmark/corpus/_pointer_test.pdf")
    finally:
        pointer.unlink()


def test_health_reports_persistence_status(client):
    p = client.get("/health").json()["persistence"]
    assert p["enabled"] is False and "HF_DATA_REPO" in p["missing"]
    assert "token" not in str(p).lower() or "DOCUMIND_DATA_TOKEN" in str(p)
