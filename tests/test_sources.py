"""S2: passage spans at ingestion, computed on read for older indexes, and the chunk/page endpoints."""

import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import INDEX_DIR, UPLOAD_DIR
from main import app
from models.database import Document, SessionLocal, init_db
from services import sources
from services.ingestion import run_ingestion

init_db()
H = {"X-Client-Id": "sources-client"}
TEXT = ("Northwind closed Q3 with revenue of 48.2 million dollars.\n\n"
        + "Filler paragraph about operations and teams. " * 40
        + "\n\nLeadership flagged three risks: a single cloud provider, hiring delays and EU data rules.")


def test_find_span_exact_then_whitespace_insensitive():
    page = "Alpha beta.\nGamma   delta\nepsilon."
    assert sources.find_span(page, "Gamma   delta") == (12, 25)
    s, e = sources.find_span(page, "Gamma delta epsilon.")             # different whitespace
    assert page[s:e] == "Gamma   delta\nepsilon."
    assert sources.find_span(page, "not there at all") is None


def test_spans_follow_overlapping_chunks_in_order():
    page = "one two three four five six seven"
    chunks = ["one two three four", "three four five six", "five six seven"]
    spans = sources.compute_spans([{"page": 1, "text": page}], chunks, [1, 1, 1])
    assert [page[a:b] for a, b in spans] == chunks


@pytest.fixture()
def doc():
    doc_id = str(uuid.uuid4())
    path = Path(UPLOAD_DIR) / f"{doc_id}.txt"
    path.write_text(TEXT, encoding="utf-8")
    info = run_ingestion(str(path), "txt", doc_id, 300, 30)
    db = SessionLocal()
    db.add(Document(id=doc_id, filename="q3.txt", file_type="txt", status="indexed", client_id=H["X-Client-Id"],
                    chunk_count=info["chunk_count"], page_count=1))
    db.commit()
    db.close()
    return doc_id


def test_ingestion_stores_a_span_for_every_chunk(doc):
    meta = json.loads((Path(INDEX_DIR) / f"{doc}_meta.json").read_text(encoding="utf-8"))
    assert len(meta["spans"]) == len(meta["chunks"]) > 2
    for chunk, (a, b) in zip(meta["chunks"], meta["spans"], strict=True):
        assert TEXT[a:b] == chunk


def test_chunk_and_page_endpoints(doc):
    c = TestClient(app)
    meta = json.loads((Path(INDEX_DIR) / f"{doc}_meta.json").read_text(encoding="utf-8"))
    last = len(meta["chunks"]) - 1
    r = c.get(f"/api/documents/{doc}/chunks/{last}", headers=H).json()
    assert r["text"] == meta["chunks"][last] and "three risks" in r["text"] and r["page"] == 1
    assert TEXT[r["span"][0]:r["span"][1]] == r["text"]
    assert c.get(f"/api/documents/{doc}/pages/1/text", headers=H).json()["text"] == TEXT
    assert c.get(f"/api/documents/{doc}/chunks/{last + 5}", headers=H).status_code == 404
    assert c.get(f"/api/documents/{doc}/pages/9/text", headers=H).status_code == 404
    other = {"X-Client-Id": "someone-else"}
    assert c.get(f"/api/documents/{doc}/chunks/0", headers=other).status_code == 404
    assert c.get(f"/api/documents/{doc}/pages/1/text", headers=other).status_code == 404


def test_older_indexes_get_spans_computed_on_read(doc):
    p = Path(INDEX_DIR) / f"{doc}_meta.json"
    meta = json.loads(p.read_text(encoding="utf-8"))
    del meta["spans"]                                           # an index made before spans existed
    p.write_text(json.dumps(meta), encoding="utf-8")
    r = TestClient(app).get(f"/api/documents/{doc}/chunks/1", headers=H).json()
    assert TEXT[r["span"][0]:r["span"][1]] == r["text"]


def test_page_text_is_read_in_the_limited_child_process(monkeypatch):
    calls = []
    monkeypatch.setattr("services.ingestion.read_document",
                        lambda path, ftype: calls.append(ftype) or ([{"page": 1, "text": "isolated read"}], 1))
    doc_id = str(uuid.uuid4())
    (Path(UPLOAD_DIR) / f"{doc_id}.txt").write_text("raw", encoding="utf-8")
    assert sources.pages(doc_id) == {1: "isolated read"} and calls == ["txt"]
