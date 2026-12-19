"""Questions about the documents themselves (services/library_questions.py), and one way to cite (services/citations.py)."""

import datetime as dt
import json
import os
import uuid
from types import SimpleNamespace as N

import pytest
from fastapi.testclient import TestClient

from config import INDEX_DIR
from main import app
from models.database import DocArtifact, Document, SessionLocal, init_db
from routers import chat
from services import artifacts, citations
from services import library_questions as L

init_db()
client = TestClient(app)


# ── Citations ──

@pytest.mark.parametrize("wrote,shown", [
    ("Due on the 5th【2】.", "Due on the 5th[2]."), ("a【3†L1-L4】", "a[3]"), ("Deposit £1,670 [p2]", "Deposit £1,670 [2]"),
    ("both [2, 3]", "both [2][3]"), ("all [1-3]", "all [1][2][3]"), ("[Passage 2] [source 3]", "[2] [3]"), ("【1, 2】", "[1][2]"),
])
def test_other_ways_of_citing_become_ours(wrote, shown):
    assert citations.normalise(wrote, 5) == shown
    assert "".join(citations.stream(list(wrote), 5)) == shown                   # the same when it arrives letter by letter


@pytest.mark.parametrize("text", ["[p. 4]", "[12]", "[x] done", "[2](http://a.b)", "list[0]", "in [2024]", "[p9]", "open [p", "【note】", "[2][3]"])
def test_anything_else_is_left_alone(text):
    assert citations.normalise(text, 5) == text and "".join(citations.stream(list(text), 5)) == text


def test_a_marker_is_held_back_only_until_it_closes():
    assert list(citations.stream(["The rent ", "[", "p2", "] is", " due"], 3)) == ["The rent ", "[2] is", " due"]


# ── Which documents? ──

@pytest.mark.parametrize("q", ["what all docs are in the library?", "tell me all the document i have uploaded", "list my files",
                               "which documents do you have", "how many pdfs have I uploaded?", "what's in my library", "summarise all my documents"])
def test_a_question_about_the_library_is_recognised(q):
    assert L.wants_list(q)


@pytest.mark.parametrize("q", ["which documents mention rent?", "what documents are required for the loan", "what do my documents say about leave?",
                               "list the files the agency must keep", "what is the list of files the court has saved", "who uploaded the report"])
def test_a_question_about_what_documents_say_is_not(q):
    assert not L.wants_list(q)


DOCS = [N(id=str(i), filename=f) for i, f in enumerate([
    "CI - Where We Stand.pdf", "Announcing the AI Billions Fund for Technology Nonprofits.txt", "New page.txt", "Case Formulation Trigger 1.pdf",
    "Northwind Q3 2026 business review (fictional).txt", "NIST AI Risk Management Framework 1.0.pdf", "NIST Cybersecurity Framework 2.0.pdf"])]
ANSWER = N(mode="library", content="CI runs on every push [2].", sources=json.dumps([{"doc_id": "3"}, {"doc_id": "0"}]))
LISTED = N(mode=L.LIST_MODE, content="You have 7", sources="[]")


@pytest.mark.parametrize("q,earlier,names,overview", [
    ("okay tell me where does ci stands?", [], ["CI - Where We Stand.pdf"], False),
    ("summarise the case formulation pdf", [], ["Case Formulation Trigger 1.pdf"], True),
    ("oh so from this document, gimme all the relevant info and summary you can find", [ANSWER], ["CI - Where We Stand.pdf"], True),
    ("what risks does this document mention?", [ANSWER], ["CI - Where We Stand.pdf"], False),
    ("the second one", [LISTED], ["Announcing the AI Billions Fund for Technology Nonprofits.txt"], True),
    ("what does this page cover?", [], ["CI - Where We Stand.pdf"], True),                    # nothing to point at: the newest
    ("compare the NIST AI framework and the NIST cybersecurity framework documents", [],
     ["NIST AI Risk Management Framework 1.0.pdf", "NIST Cybersecurity Framework 2.0.pdf"], False),
])
def test_the_document_meant_is_found(q, earlier, names, overview):
    f = L.focus(q, q, DOCS, earlier)
    assert [d.filename for d in f.docs] == names and f.overview is overview


@pytest.mark.parametrize("q", ["How does the system handle new security holes?", "what's new on this page?", "what is a framework?",
                               "when was the AI technology fund announced", "What was Northwind's revenue in Q3 2026?"])
def test_anything_unclear_still_searches_everything(q):
    assert L.focus(q, q, DOCS, []).docs == []


# ── In a chat ──

@pytest.fixture
def me(monkeypatch):
    owner = f"web-{uuid.uuid4()}"
    with SessionLocal() as db:
        for k, (name, text) in enumerate([("CI - Where We Stand.pdf", ["CI runs on every push.", "Two jobs are red."]), ("Lease.pdf", ["Rent is due on the fifth."])]):
            doc_id = str(uuid.uuid4())
            db.add(Document(id=doc_id, filename=name, file_type="pdf", page_count=2, status="indexed", client_id=owner,
                            upload_date=dt.datetime(2026, 12, 9 - k)))
            with open(os.path.join(INDEX_DIR, f"{doc_id}_meta.json"), "w", encoding="utf-8") as f:
                json.dump({"chunks": text, "pages": [1] * len(text)}, f)
        db.commit()
    seen = []

    def stream(messages, temperature):
        seen.append(messages[-1]["content"])
        yield "Two jobs "
        yield "are red [p"
        yield "2]."

    monkeypatch.setattr(chat, "stream_response", stream)
    monkeypatch.setattr(chat.web_lookup, "gap", lambda *a, **k: pytest.fail("a question about their own files went to the web"))
    return {"id": owner, "prompts": seen}


def _ask(me, q, **kw):
    r = client.post("/api/chat/", json={"query": q, "mode": "rag", "notion": False, **kw}, headers={"X-Client-Id": me["id"]})
    assert r.status_code == 200, r.text
    body, tail = r.text.split("__SESSION_ID__")
    sid, src = tail.split("__SOURCES__")
    return body.split("\n⟦trace")[0], sid, json.loads(src)


def test_listing_names_the_documents_without_a_model(me):
    text, sid, _ = _ask(me, "what all docs are in the library?")
    assert "**2 documents**" in text and "1. **CI - Where We Stand.pdf** · 2 pages · added 9 Dec" in text and "2. **Lease.pdf**" in text
    assert me["prompts"] == []
    # and "the second one" then means the second on that list
    text, _, sources = _ask(me, "tell me about the second one", session_id=sid)
    assert {s["filename"] for s in sources} == {"Lease.pdf"} and "Rent is due" in me["prompts"][0]


def test_an_overview_reads_the_whole_document_and_cites_it(me):
    text, _, sources = _ask(me, "summarise the CI where we stand document")
    assert text.strip() == "Two jobs are red [2]."
    assert [s["filename"] for s in sources] == ["CI - Where We Stand.pdf"] * 2 and "CI runs on every push." in me["prompts"][0]


def test_an_overview_uses_the_brief_when_there_is_one(me):
    with SessionLocal() as db:
        d = db.query(Document).filter(Document.client_id == me["id"], Document.filename == "Lease.pdf").one()
        db.add(DocArtifact(doc_id=d.id, kind="brief", status="ready", params="{}", params_hash=artifacts.params_hash(artifacts.KINDS["brief"], {}),
                           payload=json.dumps({"title": "Lease", "summary": [{"text": "Rent is due on the fifth.", "cites": [{"chunk_id": 0, "page": 1}]}]})))
        db.commit()
    text, _, sources = _ask(me, "summarise the lease document")
    assert "Rent is due on the fifth. [1]" in text and sources[0]["filename"] == "Lease.pdf" and me["prompts"] == []


def test_an_empty_library_says_how_to_start():
    r = client.post("/api/chat/", json={"query": "list my documents", "mode": "rag"}, headers={"X-Client-Id": f"web-{uuid.uuid4()}"})
    assert "Your library is empty" in r.text
