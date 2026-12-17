"""2.1 collections (routers/collections.py, services/collections.py): owner-only, references not copies, no orphans."""

import datetime
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Collection, CollectionDocument, Document, SessionLocal, init_db
from services import accounts
from services.demo import DEMO_CLIENT

init_db()
client = TestClient(app)


def _h(owner: str) -> dict:
    return {"X-Client-Id": owner}


def _doc(owner: str, name: str = "notes.txt") -> str:
    db = SessionLocal()
    try:
        d = Document(id=str(uuid.uuid4()), filename=name, file_type="txt", file_size=10, status="indexed", client_id=owner)
        db.add(d)
        db.commit()
        return d.id
    finally:
        db.close()


def _new(owner: str, **body) -> dict:
    r = client.post("/api/collections", json={"name": "Q3 board pack", **body}, headers=_h(owner))
    assert r.status_code == 200, r.text
    return r.json()


def test_a_collection_holds_the_owners_documents_and_lists_them():
    me = str(uuid.uuid4())
    a, b = _doc(me, "a.txt"), _doc(me, "b.txt")
    c = _new(me, description="  for the board  ", document_ids=[a, b, a])        # duplicates ignored
    assert c["name"] == "Q3 board pack" and c["description"] == "for the board" and c["documents"] == 2
    assert [d["filename"] for d in c["document_list"]] == ["a.txt", "b.txt"] and c["created_at"].endswith("Z")
    listed = client.get("/api/collections", headers=_h(me)).json()
    assert [(x["id"], x["documents"], x["document_ids"]) for x in listed] == [(c["id"], 2, [a, b])]
    renamed = client.patch(f"/api/collections/{c['id']}", json={"name": "  Board  pack "}, headers=_h(me)).json()
    assert renamed["name"] == "Board pack"


def test_other_peoples_collections_and_documents_are_out_of_reach():
    me, them = str(uuid.uuid4()), str(uuid.uuid4())
    c = _new(me)
    for method, path in (("get", ""), ("patch", ""), ("delete", ""), ("post", "/documents")):
        kw = {"json": {"name": "x"}} if method == "patch" else {"json": {"document_ids": [_doc(them)]}} if method == "post" else {}
        assert getattr(client, method)(f"/api/collections/{c['id']}{path}", headers=_h(them), **kw).status_code == 404
    assert client.get("/api/collections", headers=_h(them)).json() == []
    theirs = _doc(them, "private.txt")
    r = client.post(f"/api/collections/{c['id']}/documents", json={"document_ids": [theirs]}, headers=_h(me))
    assert r.status_code == 400 and "aren't yours" in r.json()["detail"]


def test_shared_demo_documents_can_be_added_to_anyones_collection():
    me = str(uuid.uuid4())
    demo = _doc(DEMO_CLIENT, "demo.pdf")
    c = _new(me, document_ids=[demo])
    assert [d["id"] for d in c["document_list"]] == [demo]


def test_names_are_required_and_limits_hold(monkeypatch):
    from services import collections as C

    me = str(uuid.uuid4())
    assert client.post("/api/collections", json={"name": "   "}, headers=_h(me)).status_code == 400
    monkeypatch.setattr(C, "MAX_COLLECTIONS", 1)
    _new(me)
    assert client.post("/api/collections", json={"name": "second"}, headers=_h(me)).status_code == 409


def test_deleting_a_document_takes_it_out_of_every_collection_and_deleting_a_collection_keeps_documents():
    me = str(uuid.uuid4())
    a, b = _doc(me, "a.txt"), _doc(me, "b.txt")
    c1, c2 = _new(me, document_ids=[a, b]), _new(me, document_ids=[a])
    assert client.delete(f"/api/documents/{a}", headers=_h(me)).status_code == 200
    assert client.get(f"/api/collections/{c1['id']}", headers=_h(me)).json()["documents"] == 1
    assert client.get(f"/api/collections/{c2['id']}", headers=_h(me)).json()["documents"] == 0
    assert client.delete(f"/api/collections/{c1['id']}", headers=_h(me)).json() == {"success": True}
    db = SessionLocal()
    try:
        assert db.get(Document, b) is not None                                      # the document stays
        assert db.query(CollectionDocument).filter(CollectionDocument.collection_id == c1["id"]).count() == 0
        assert db.query(CollectionDocument).filter(CollectionDocument.document_id == a).count() == 0
    finally:
        db.close()


def test_removing_one_document_from_a_collection():
    me = str(uuid.uuid4())
    a, b = _doc(me, "a.txt"), _doc(me, "b.txt")
    c = _new(me, document_ids=[a, b])
    after = client.delete(f"/api/collections/{c['id']}/documents/{a}", headers=_h(me)).json()
    assert [d["id"] for d in after["document_list"]] == [b]
    assert client.delete(f"/api/collections/{c['id']}/documents/{a}", headers=_h(me)).status_code == 404


def test_pruning_removes_stale_collections_and_memberships_of_pruned_documents():
    from services import persistence

    me = str(uuid.uuid4())
    keep, old_doc = _doc(me, "fresh.txt"), _doc(me, "old.txt")
    stale, fresh = _new(me, document_ids=[old_doc]), _new(me, document_ids=[keep, old_doc])
    past = datetime.datetime(2020, 1, 1)
    db = SessionLocal()
    try:
        db.get(Document, old_doc).upload_date = past
        db.get(Collection, stale["id"]).updated_at = past
        db.commit()
    finally:
        db.close()
    persistence.prune()
    db = SessionLocal()
    try:
        assert db.get(Collection, stale["id"]) is None
        assert db.query(CollectionDocument).filter(CollectionDocument.collection_id == stale["id"]).count() == 0
        assert [r.document_id for r in db.query(CollectionDocument).filter(CollectionDocument.collection_id == fresh["id"])] == [keep]
    finally:
        db.close()


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setenv("API_AUTH_SECRET", "test-secret-" + "x" * 40)
    accounts._seen.clear()


def test_signing_in_claims_the_browsers_collections_and_deleting_the_account_removes_them(secret):
    device, sub = str(uuid.uuid4()), f"github:{uuid.uuid4().int % 10**8}"
    c = _new(device, document_ids=[_doc(device, "mine.txt")])
    token = {"Authorization": f"Bearer {accounts.mint_token(sub)}"}
    moved = client.post("/api/account/claim", headers={**token, "X-Client-Id": device}).json()["moved"]
    assert moved.get("collections") == 1
    assert [x["id"] for x in client.get("/api/collections", headers=token).json()] == [c["id"]]
    assert client.delete("/api/account", headers=token).status_code == 200
    db = SessionLocal()
    try:
        assert db.get(Collection, c["id"]) is None
        assert db.query(CollectionDocument).filter(CollectionDocument.collection_id == c["id"]).count() == 0
    finally:
        db.close()
