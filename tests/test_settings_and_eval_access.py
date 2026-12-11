"""Per-visitor answer settings (services/rag_settings.py) and locked-down evaluation endpoints (routers/eval.py)."""

import json
import os
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db


@pytest.fixture(scope="module")
def client():
    init_db()
    return TestClient(app)


def _h(cid):
    return {"X-Client-Id": cid}


# ── Settings ──

def test_one_visitors_settings_dont_change_anyone_elses(client):
    a, b = f"a-{uuid.uuid4()}", f"b-{uuid.uuid4()}"
    before = client.get("/api/settings/", headers=_h(b)).json()
    r = client.put("/api/settings/", json={"temperature": 1.2, "response_mode": "detailed"}, headers=_h(a))
    assert r.status_code == 200
    assert client.get("/api/settings/", headers=_h(a)).json()["temperature"] == 1.2
    assert client.get("/api/settings/", headers=_h(b)).json() == before          # untouched


@pytest.mark.parametrize("body,reason", [
    ({"top_k": 10000}, "top_k must be between 1 and 10"),
    ({"chunk_size": 1}, "chunk_size must be between 256 and 2048"),
    ({"temperature": 50}, "temperature must be between 0.0 and 1.5"),
    ({"response_mode": "<script>"}, "response_mode must be one of"),
    ({"chunk_size": 256, "chunk_overlap": 300}, "chunk_overlap must be smaller than chunk_size"),
])
def test_values_outside_what_the_settings_page_offers_are_refused(client, body, reason):
    r = client.put("/api/settings/", json=body, headers=_h(f"v-{uuid.uuid4()}"))
    assert r.status_code == 422 and reason in r.json()["detail"]


def test_settings_need_a_visitor(client):
    assert client.put("/api/settings/", json={"temperature": 0.5}).status_code == 400


def test_uploads_are_chunked_with_the_uploaders_settings(client, monkeypatch, tmp_path):
    from routers import documents

    cid = f"up-{uuid.uuid4()}"
    client.put("/api/settings/", json={"chunk_size": 512, "chunk_overlap": 64}, headers=_h(cid))
    seen = {}

    def fake_ingestion(path, ftype, doc_id, chunk_size, chunk_overlap, **_):
        seen.update(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return {"page_count": 1, "chunk_count": 1, "index_path": "x", "summary": "s"}

    monkeypatch.setattr(documents, "run_ingestion", fake_ingestion)
    doc_id = str(uuid.uuid4())
    db = SessionLocal()
    db.add(Document(id=doc_id, filename="n.txt", file_type="txt", file_size=1, status="processing", client_id=cid))
    db.commit()
    db.close()
    documents.process_document(doc_id, str(tmp_path / "n.txt"), "txt")
    assert seen == {"chunk_size": 512, "chunk_overlap": 64}


# ── Evaluation endpoints ──

def test_evaluation_runs_are_off_without_an_admin_token(client, monkeypatch):
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    body = {"doc_id": str(uuid.uuid4())}
    assert client.post("/api/eval/run", json=body).status_code == 403
    assert client.post("/api/eval/golden-set", json=body).status_code == 403


def test_evaluation_runs_need_the_right_token(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "operator-secret")
    body = {"doc_id": str(uuid.uuid4())}
    assert client.post("/api/eval/run", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 403
    assert client.post("/api/eval/run", json=body).status_code == 403


def test_a_document_id_cant_reach_outside_the_eval_folders(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "operator-secret")
    auth = {"Authorization": "Bearer operator-secret"}
    for bad in ("../../escape", "..\\..\\escape", "/etc/passwd", "x" * 40):
        r = client.post("/api/eval/golden-set", json={"doc_id": bad}, headers=auth)
        assert r.status_code == 404, bad
    assert not any(Path(".").glob("escape*.json")) and not Path("../escape.json").exists()


def test_eval_results_are_only_for_the_documents_owner(client):
    owner, other = f"o-{uuid.uuid4()}", f"x-{uuid.uuid4()}"
    doc_id = str(uuid.uuid4())
    db = SessionLocal()
    db.add(Document(id=doc_id, filename="r.txt", file_type="txt", file_size=1, status="indexed", client_id=owner))
    db.commit()
    db.close()
    path = Path("evals/results") / f"{doc_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": {"hit_rate": 1.0}}))
    try:
        assert client.get(f"/api/eval/results/{doc_id}", headers=_h(owner)).json()["summary"]["hit_rate"] == 1.0
        assert client.get(f"/api/eval/results/{doc_id}", headers=_h(other)).status_code == 404
        assert client.get(f"/api/eval/results/{doc_id}").status_code == 404
        assert client.get(f"/api/eval/status/{doc_id}", headers=_h(other)).status_code == 404
        assert client.get(f"/api/eval/golden-set/{doc_id}", headers=_h(other)).status_code == 404
    finally:
        os.remove(path)


# ── Signed download links ──

def _stored_doc(owner: str, text: str = "Original file body.") -> str:
    from config import UPLOAD_DIR

    doc_id = str(uuid.uuid4())
    Path(UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    Path(UPLOAD_DIR, f"{doc_id}.txt").write_text(text, encoding="utf-8")
    db = SessionLocal()
    db.add(Document(id=doc_id, filename="f.txt", file_type="txt", file_size=len(text), status="indexed", client_id=owner))
    db.commit()
    db.close()
    return doc_id


def test_a_bare_document_id_no_longer_opens_the_file(client):
    doc_id = _stored_doc(f"o-{uuid.uuid4()}")
    r = client.get(f"/api/documents/{doc_id}/download")
    assert r.status_code == 403 and "expired or isn't valid" in r.json()["detail"]


def test_the_token_from_the_owners_document_list_opens_it(client):
    owner = f"o-{uuid.uuid4()}"
    doc_id = _stored_doc(owner)
    listed = next(d for d in client.get("/api/documents/", headers=_h(owner)).json() if d["id"] == doc_id)
    r = client.get(f"/api/documents/{doc_id}/download?inline=true&t={listed['download_token']}")
    assert r.status_code == 200 and r.text == "Original file body."
    other = client.get("/api/documents/", headers=_h(f"x-{uuid.uuid4()}")).json()
    assert all(d["id"] != doc_id for d in other)                         # nobody else is handed a token


def test_a_token_opens_only_its_own_document_and_only_until_it_expires(client):
    from services import links

    a, b = _stored_doc(f"o-{uuid.uuid4()}"), _stored_doc(f"o-{uuid.uuid4()}")
    assert client.get(f"/api/documents/{b}/download?t={links.sign(a)}").status_code == 403
    expired = links.sign(a, now=0)                                       # expired in 1970
    assert client.get(f"/api/documents/{a}/download?t={expired}").status_code == 403
    assert client.get(f"/api/documents/{a}/download?t=garbage").status_code == 403


def test_the_owner_can_download_with_their_client_id(client):
    owner = f"o-{uuid.uuid4()}"
    doc_id = _stored_doc(owner)
    assert client.get(f"/api/documents/{doc_id}/download", headers=_h(owner)).status_code == 200
    assert client.get(f"/api/documents/{doc_id}/download", headers=_h("someone-else")).status_code == 403
