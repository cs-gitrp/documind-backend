"""D4 browser extension, backend side: pairing codes and importing text the extension captured."""

import datetime as dt
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import init_db
from services import pairing

init_db()
client = TestClient(app)


# ── Pairing ──

def test_a_code_links_the_extension_to_the_browsers_library_once():
    owner = f"web-{uuid.uuid4()}"
    r = client.post("/api/pair/start", headers={"X-Client-Id": owner}).json()
    code = r["code"]
    assert len(code) == 9 and code[4] == "-" and r["expires_in"] == 600
    assert all(c in pairing.ALPHABET for c in code.replace("-", ""))
    got = client.post("/api/pair/claim", json={"code": code.lower().replace("-", " ")}).json()   # typed loosely
    assert got == {"client_id": owner}
    again = client.post("/api/pair/claim", json={"code": code})
    assert again.status_code == 404 and "expired" in again.json()["detail"]                      # single use


def test_a_new_code_cancels_the_older_one():
    owner = f"web-{uuid.uuid4()}"
    old = client.post("/api/pair/start", headers={"X-Client-Id": owner}).json()["code"]
    new = client.post("/api/pair/start", headers={"X-Client-Id": owner}).json()["code"]
    assert client.post("/api/pair/claim", json={"code": old}).status_code == 404
    assert client.post("/api/pair/claim", json={"code": new}).json()["client_id"] == owner


def test_expired_and_malformed_codes_fail(monkeypatch):
    owner = f"web-{uuid.uuid4()}"
    code, _ = pairing.start(owner)
    later = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=11)
    monkeypatch.setattr(pairing, "_now", lambda: later)
    assert pairing.claim(code) is None
    assert pairing.claim("0O1I-LLLL") is None and pairing.claim("short") is None and pairing.claim("") is None


def test_starting_needs_a_browser_id():
    assert client.post("/api/pair/start").status_code == 400


def test_guessing_codes_is_rate_limited(monkeypatch):
    monkeypatch.setenv("LIMITS_ENABLED", "1")
    from services import limits

    limits._buckets.clear()
    codes = [client.post("/api/pair/claim", json={"code": "ABCD-EFGH"}).status_code for _ in range(7)]
    assert codes[:5] == [404] * 5 and codes[5] == 429
    limits._buckets.clear()


# ── Import text captured by the extension ──

H = {"X-Client-Id": "ext-client"}
ARTICLE = [{"text": "Photosynthesis is how green plants turn light, water and carbon dioxide into sugar. " * 3},
           {"text": "Chlorophyll in the leaves absorbs mostly red and blue light, which is why leaves look green. " * 3}]


def _doc(doc_id):
    return next(d for d in client.get("/api/documents/", headers=H).json() if d["id"] == doc_id)


def test_a_captured_page_keeps_its_sections_and_source():
    r = client.post("/api/documents/import-text", headers=H,
                    json={"title": "Photosynthesis | Encyclopedia", "url": "https://example.org/photosynthesis", "pages": ARTICLE})
    assert r.status_code == 200, r.text
    d = _doc(r.json()["id"])
    assert d["status"] == "indexed" and d["page_count"] == 2 and d["source_url"] == "https://example.org/photosynthesis"
    assert d["filename"] == "Photosynthesis Encyclopedia.txt"
    p2 = client.get(f"/api/documents/{d['id']}/pages/2/text", headers=H).json()["text"]
    assert p2.startswith("Chlorophyll in the leaves")


def test_only_web_links_are_kept_as_sources():
    r = client.post("/api/documents/import-text", headers=H,
                    json={"title": "x", "url": "javascript:alert(1)", "pages": ARTICLE})
    assert _doc(r.json()["id"])["source_url"] is None


def test_a_video_transcript_keeps_the_start_time_of_each_part():
    parts = [{"text": f"In minute {i} the lecturer explains part {i} of the topic in some detail for the class.", "start_s": 60.0 * i}
             for i in range(3)]
    r = client.post("/api/documents/import-text", headers=H,
                    json={"title": "Lecture 4", "url": "https://www.youtube.com/watch?v=abc123", "kind": "youtube", "pages": parts})
    d = _doc(r.json()["id"])
    assert d["page_count"] == 3 and d["media"] == {"kind": "youtube", "timestamps": [0.0, 60.0, 120.0]}
    bad = client.post("/api/documents/import-text", headers=H,
                      json={"title": "x", "kind": "youtube", "pages": [{"text": "a " * 30}, {"text": "b " * 30, "start_s": 5}]})
    assert bad.status_code == 400 and "start time" in bad.json()["detail"]


def test_too_little_text_is_refused():
    r = client.post("/api/documents/import-text", headers=H, json={"title": "x", "pages": [{"text": "Sign in to continue."}]})
    assert r.status_code == 400 and "Too little text" in r.json()["detail"]
    r = client.post("/api/documents/import-text", headers=H, json={"title": "x", "pages": [{"text": "   "}]})
    assert r.status_code == 400


def test_plain_text_files_are_still_one_page(tmp_path):
    from services.ingestion import load_document

    f = tmp_path / "a.txt"
    f.write_text("One page of text.\nWith two lines.", encoding="utf-8")
    pages, n = load_document(str(f), "txt")
    assert n == 1 and pages[0]["text"].startswith("One page")


@pytest.fixture(autouse=True, scope="module")
def _cleanup():
    yield
    from models.database import Document, SessionLocal

    db = SessionLocal()
    db.query(Document).filter(Document.client_id == "ext-client").delete(synchronize_session=False)
    db.commit()
    db.close()
