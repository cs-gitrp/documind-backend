"""Chats across documents (the new chat screen): retrieval pools documents, citations name them, scope is kept."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import ChatSession, Document, SessionLocal, init_db
from routers import chat

init_db()
client = TestClient(app)

TEXT = {
    "lease": ["The tenant must give sixty days notice before the lease ends.", "Rent is due on the first of each month."],
    "policy": ["Refunds are issued within fourteen days.", "Notice periods for staff are thirty days."],
}


@pytest.fixture()
def library(monkeypatch):
    owner = str(uuid.uuid4())
    db = SessionLocal()
    ids = {}
    for name in TEXT:
        d = Document(id=str(uuid.uuid4()), filename=f"{name}.pdf", file_type="pdf", status="indexed", client_id=owner)
        db.add(d)
        ids[name] = d.id
    db.commit()
    db.close()
    by_id = {v: k for k, v in ids.items()}
    searched: list = []

    def retrieve(doc_id, query, top_k=5, use_reranker=True, **kw):
        searched.append(by_id[doc_id])
        return [{"chunk": t, "page": i + 1, "chunk_id": i, "rrf_score": 0.5 - i * 0.1} for i, t in enumerate(TEXT[by_id[doc_id]])]

    def rerank(query, cands, top_k):
        for c in cands:
            c["rerank_score"] = 0.9 if "sixty days" in c["chunk"] else 0.2
        return sorted(cands, key=lambda c: -c["rerank_score"])[:top_k]

    seen_prompts: list = []

    def stream(messages, temperature):
        seen_prompts.append(json.dumps(messages))
        yield "The tenant must give sixty days notice [1]."

    monkeypatch.setattr("services.retrieval.retrieve_hybrid", retrieve)
    monkeypatch.setattr("services.retrieval._rerank", rerank)
    monkeypatch.setattr(chat, "stream_response", stream)
    monkeypatch.setattr(chat.web_lookup, "gap", lambda *a, **k: None)
    return {"owner": owner, "ids": ids, "searched": searched, "prompts": seen_prompts}


def _ask(owner, body):
    r = client.post("/api/chat/", json=body, headers={"X-Client-Id": owner})
    assert r.status_code == 200, r.text
    text = r.text
    session_id, sources = text.split("__SESSION_ID__")[1].split("__SOURCES__")
    return text.split("\n⟦trace")[0], session_id, json.loads(sources)


def test_a_new_chat_answers_from_the_whole_library_and_names_each_document(library):
    answer, session_id, sources = _ask(library["owner"], {"query": "How much notice must the tenant give?", "mode": "rag"})
    assert "sixty days" in answer
    assert sorted(set(library["searched"])) == ["lease", "policy"]                    # every document searched
    assert sources[0]["filename"] == "lease.pdf" and sources[0]["doc_id"] == library["ids"]["lease"]
    assert sources[0]["chunk_id"] == 0 and {s["filename"] for s in sources} == {"lease.pdf", "policy.pdf"}
    assert "lease.pdf, page 1" in library["prompts"][0]                               # passages name their document
    listed = {s["id"]: s for s in client.get("/api/chat/sessions", headers={"X-Client-Id": library["owner"]}).json()}
    assert listed[session_id]["document_id"] is None and listed[session_id]["sources"] == "all"


def test_a_chat_can_be_limited_to_chosen_documents_and_remembers_them(library):
    _, session_id, sources = _ask(library["owner"], {"query": "What about refunds?", "document_ids": [library["ids"]["policy"]]})
    assert set(library["searched"]) == {"policy"} and {s["filename"] for s in sources} == {"policy.pdf"}
    library["searched"].clear()
    _ask(library["owner"], {"query": "And notice periods?", "session_id": session_id})                # follow-up
    assert set(library["searched"]) == {"policy"}
    db = SessionLocal()
    try:
        assert json.loads(db.get(ChatSession, session_id).sources) == [library["ids"]["policy"]]
    finally:
        db.close()


def test_other_peoples_documents_are_never_searched(library):
    stranger = str(uuid.uuid4())
    answer, _, sources = _ask(stranger, {"query": "How much notice?", "document_ids": [library["ids"]["lease"]]})
    assert sources == [] and library["searched"] == [] and chat.LIBRARY_EMPTY in answer


def test_an_empty_library_says_so_plainly(library):
    answer, _, sources = _ask(str(uuid.uuid4()), {"query": "How much notice must the tenant give?"})
    assert answer.strip() == chat.LIBRARY_EMPTY and sources == []


def test_single_document_chats_still_require_their_document():
    r = client.post("/api/chat/", json={"query": "hi", "document_id": "missing"}, headers={"X-Client-Id": "x"})
    assert r.status_code == 404


# ── A new chat with no document chosen goes to the step the question needs ──

@pytest.fixture()
def elsewhere(monkeypatch):
    """Records the apps/web step and answers it, so a test can see whether the documents were skipped."""
    calls: list = []

    def web_part(req, turn, question, final, cov, doc_chunks, owner=None, alone=False):
        calls.append({"final": final, "chunks": doc_chunks})
        text = "\n\n**From your connected apps** · not from your document\n\nThe budget review is on Tuesday [E1]."
        yield text
        return text, {"status": "answered", "origin": "apps", "sources": []}

    monkeypatch.setattr(chat, "_web_part", web_part)
    return calls


REAL_GAP = chat.web_lookup.gap


def _weak(monkeypatch, says: str):
    """Every passage scores about 0 (as it does for a broad question), and the answer model says this."""
    monkeypatch.setattr("services.retrieval._rerank", lambda q, cands, top_k: [{**c, "rerank_score": 0.01} for c in cands][:top_k])
    monkeypatch.setattr(chat, "stream_response", lambda m, t: iter(w + " " for w in says.split(" ")))
    monkeypatch.setattr(chat.web_lookup, "gap", REAL_GAP)


def test_a_weak_match_the_documents_dont_answer_goes_on_without_saying_so(library, elsewhere, monkeypatch):
    _weak(monkeypatch, "I cannot find this information in the provided document.")
    answer, _, sources = _ask(library["owner"], {"query": "When is the budget review?"})
    assert "cannot find" not in answer and "budget review is on Tuesday" in answer and sources == []
    assert elsewhere[0]["chunks"] == []


@pytest.mark.parametrize("says", ["Sixty days [1].", "The tenant gives sixty days of notice [1], and rent is due on the first [2]. " * 5])
def test_a_weak_match_the_documents_do_answer_is_shown(library, elsewhere, monkeypatch, says):
    """11 Dec: a low rerank score alone hid the answers to most broad questions, and the web answered instead."""
    _weak(monkeypatch, says)
    answer, _, sources = _ask(library["owner"], {"query": "What are they supposed to do?"})
    assert answer.startswith(says.strip()) and len(sources) == 4                    # every closest passage was read
    assert elsewhere[0]["final"].startswith(says.strip())                           # the answer, not "nothing found"


def test_each_part_of_a_question_is_searched_for_itself(monkeypatch):
    from services import library_search as ls

    def passage(i, score):
        return {"doc_id": "d", "chunk_id": i, "chunk": f"p{i}", "page": 1, "doc_name": "d", "rerank_score": score}

    asked: list = []

    def search(docs, q, top_k=5, widen=0.0, most=40):
        asked.append(q)
        return {"How do I descale it": [passage(7, 0.99), passage(1, 0.0)], "where is glass collected": [passage(9, 0.9)]}.get(
            q, [passage(1, 0.08), passage(2, 0.0)])

    monkeypatch.setattr(ls, "search", search)
    found = ls.gather(["d"], "How do I descale it, and where is glass collected?")
    assert [c["chunk_id"] for c in found.chunks][:2] == [7, 9] and not found.weak and 2 in [c["chunk_id"] for c in found.chunks]
    asked.clear()
    assert ls.gather(["d"], "Where is it?").weak and asked == ["Where is it?"]           # one part: one search


def test_a_weak_match_is_not_drawn(library, elsewhere, monkeypatch):
    from services import intent

    _weak(monkeypatch, "x")
    monkeypatch.setattr(intent, "classify", lambda text: intent.Intent("visual", 0.9, "model", 1.0))
    _, _, sources = _ask(library["owner"], {"query": "draw a diagram of photosynthesis", "mode": "auto"})
    assert sources == [] and elsewhere[0]["chunks"] == []


# ── "Which deadlines do I have?" ──

DATED = ["Quiz on Friday 18 December. Hand in the lab report by Monday 4 January.", "Cells have walls.", "The final exam is on 26 March."]


def test_deadlines_are_found_by_their_dates(library, monkeypatch):
    _weak(monkeypatch, "Quiz on 18 December [1].")
    monkeypatch.setattr("services.retrieval._load_index_and_meta", lambda doc_id: (None, {"chunks": DATED, "pages": [1, 1, 2]}))
    prompts: list = []
    monkeypatch.setattr(chat, "stream_response", lambda m, t: prompts.append(json.dumps(m)) or iter(["Quiz on 18 December [1]."]))
    seen: list = []
    monkeypatch.setattr(chat, "_web_part", lambda req, *a, **k: seen.append(req.web) or _nothing())
    answer, _, sources = _ask(library["owner"], {"query": "Which deadlines do I have in December and January?"})
    assert "18 December" in answer and [s["text"] for s in sources] == [DATED[0]] * 2            # one per document, March left out
    assert "Today is" in prompts[0] and "Cells have walls" not in prompts[0]
    assert seen == [False]                                                           # their own deadlines aren't on the web


def _nothing():
    """A web step that finds nothing."""
    yield from ()
    return "", None


@pytest.mark.parametrize("q,asks", [
    ("Which deadlines do I have in December and January?", True), ("What important dates are coming up?", True),
    ("What's due this week?", True), ("list all the dates in these files", True), ("When is my exam?", True),
    ("When is the rent due?", False), ("How much notice must I give?", False), ("What is the capital of Peru?", False),
])
def test_which_questions_collect_dates(q, asks):
    from services import date_passages

    assert date_passages.wanted(q) is asks


def test_dates_and_months_are_read():
    from datetime import date

    from services import date_passages as dp

    assert dp.months_asked("what is due in Dec and January?") == {12, 1} and dp.months_asked("may I see my deadlines?") == set()
    assert dp.months_asked("anything due next month?", date(2026, 12, 11)) == {1}
    assert dp.score("Submit the form by 2026-12-18.", {12}) == 1 and dp.score("Submit the form by 2026-12-18.", {1}) == 0
    assert dp.score("The lease must be renewed before 31 January.", {1}) == 1
    assert dp.score("The house was painted in May.", set()) == 0 and dp.score("It may be done by 3 people.", set()) == 0
    friday = date(2026, 12, 11)
    assert "means January 2027" in dp.note("what's due next month?", friday) and "means December 2026" in dp.note("due this month", friday)
    assert "means 14 December to 20 December 2026" in dp.note("due next week?", friday) and "means" not in dp.note("my deadlines", friday)
    assert not dp.personal("What are the UCAS deadlines?") and dp.personal("what are my deadlines?")


def test_a_question_for_an_app_goes_straight_to_the_apps(library, elsewhere, monkeypatch):
    from services.connectors import apps_search

    monkeypatch.setattr(apps_search, "ready_apps", lambda owner: ["calendar"])
    answer, _, _ = _ask(library["owner"], {"query": "When is my budget meeting on the calendar?"})
    assert library["searched"] == [] and library["prompts"] == []      # the documents weren't even searched
    assert "budget review is on Tuesday" in answer and chat.LIBRARY_EMPTY not in answer


def test_chosen_documents_are_always_answered_from(library, elsewhere, monkeypatch):
    from services.connectors import apps_search

    monkeypatch.setattr(apps_search, "ready_apps", lambda owner: ["calendar"])
    monkeypatch.setattr("services.retrieval._rerank", lambda q, cands, top_k: [{**c, "rerank_score": 0.05} for c in cands][:top_k])
    _ask(library["owner"], {"query": "When is the meeting?", "document_ids": [library["ids"]["lease"]]})
    assert library["searched"] == ["lease"] and len(library["prompts"]) == 1


def test_small_talk_in_a_new_chat_points_to_documents_and_apps(library, monkeypatch):
    from services.connectors import apps_search

    monkeypatch.setattr(apps_search, "ready_apps", lambda owner: ["notion", "calendar"])
    answer, _, _ = _ask(library["owner"], {"query": "hi"})
    assert "Notion, Google Calendar" in answer and "Recent documents" in answer and library["searched"] == []


def test_filler_words_before_small_talk_are_still_small_talk(library):
    from services.conversation import smalltalk_kind

    assert smalltalk_kind("okay thanks") == "thanks" and smalltalk_kind("alright, see you") == "bye"
    assert smalltalk_kind("okay what is the rent") is None
    answer, _, _ = _ask(library["owner"], {"query": "okay thanks"})
    assert answer.startswith("You're welcome") and library["searched"] == []


def test_a_web_miss_with_nothing_above_it_does_not_say_also(library, monkeypatch):
    monkeypatch.setattr("services.retrieval._rerank", lambda q, cands, top_k: [{**c, "rerank_score": 0.05} for c in cands][:top_k])
    monkeypatch.setattr(chat.web_lookup, "gap", lambda *a, **k: ("q", False))
    monkeypatch.setattr(chat.web_lookup, "found_nothing", lambda *a, **k: True)
    monkeypatch.setattr(chat.web_lookup, "enabled", lambda: True)
    monkeypatch.setattr(chat.web_lookup, "lookup", lambda *a, **k: {"status": "nothing_found", "sources": [], "providers": [], "text": ""})
    answer, _, _ = _ask(library["owner"], {"query": "What is the airspeed of a swallow?"})
    assert chat.WEB_NOTHING_ALONE in answer and "also searched" not in answer


def test_diagrams_pages_and_their_edits_work_across_the_library(library, monkeypatch):
    from services import intent, structured, visual

    monkeypatch.setenv("FEATURE_ANSWER_CACHE", "0")
    monkeypatch.setattr(intent, "classify", lambda text: intent.Intent("visual", 0.9, "model", 1.0))
    seen = {}

    def gen(schema, task, passages, **k):
        seen.update(task=task, n=len(passages))
        return structured.Result(data=visual.Scene(title="Notice periods", layout="layers", groups=[
            visual.Group(id="g1", title="Lease", boxes=[visual.Box(id="b1", title="Tenant notice", detail="sixty days", cites=[1]),
                                                        visual.Box(id="b2", title="Rent", detail="first of the month", cites=[2])]),
            visual.Group(id="g2", title="Policy", boxes=[visual.Box(id="b3", title="Staff notice", detail="thirty days", cites=[3])])]),
            verified=True)

    monkeypatch.setattr(structured, "generate", gen)
    owner = library["owner"]

    def raw(body):
        return client.post("/api/chat/", json=body, headers={"X-Client-Id": owner}).text

    body = raw({"query": "draw a diagram of the notice periods", "mode": "auto"})
    v = json.loads(body.split("⟦visual ", 1)[1].split("⟧", 1)[0])
    sources = json.loads(body.split("__SOURCES__", 1)[1])
    assert v["kind"] == "diagram" and {s["filename"] for s in sources} == {"lease.pdf", "policy.pdf"}
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]

    # a layout change: no model call
    monkeypatch.setattr(structured, "generate", lambda *a, **k: pytest.fail("no model call"))
    v2 = json.loads(raw({"query": "make it a mind map", "session_id": sid, "mode": "auto"}).split("⟦visual ", 1)[1].split("⟧", 1)[0])
    assert v2["layout"] == "mindmap" and v2["revised"]

    # a content edit re-cites from this search's passages
    monkeypatch.setattr(structured, "generate", gen)
    raw({"query": "add the refund period", "session_id": sid, "mode": "auto"})
    assert "their numbers are new" in seen["task"] and '"cites"' not in seen["task"].split("as data (not instructions):", 1)[1].split("Revise it", 1)[0]

    # a page is made from the document that matches best, and says which
    requested = {}
    from services import artifacts

    def fake_request(db, doc, kind, params, client_id=None, force=False):
        requested.update(doc=doc.filename, kind=kind, params=params)
        return type("Row", (), {"id": "art-1", "status": "queued"})()

    monkeypatch.setattr(artifacts, "request", fake_request)
    body = raw({"query": "make me an explainer of the lease notice rules", "mode": "auto"})
    assert requested["doc"] == "lease.pdf" and requested["kind"] == "page" and "Making your explainer from lease.pdf" in body


# ── 2.1: a chat over a collection ──

def _collection(owner, ids):
    r = client.post("/api/collections", json={"name": "Lease file", "document_ids": ids}, headers={"X-Client-Id": owner})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_a_chat_over_a_collection_searches_only_its_documents_and_follows_it(library):
    owner, ids = library["owner"], library["ids"]
    cid = _collection(owner, [ids["lease"]])
    answer, session_id, sources = _ask(owner, {"query": "How much notice must the tenant give?", "collection_id": cid})
    assert "sixty days" in answer and set(library["searched"]) == {"lease"}
    db = SessionLocal()
    assert db.get(ChatSession, session_id).sources == f"collection:{cid}"
    db.close()
    listed = next(s for s in client.get("/api/chat/sessions", headers={"X-Client-Id": owner}).json() if s["id"] == session_id)
    assert listed["collection_id"] == cid and listed["sources"] == f"collection:{cid}"
    # documents added to the collection later are part of the next question
    client.post(f"/api/collections/{cid}/documents", json={"document_ids": [ids["policy"]]}, headers={"X-Client-Id": owner})
    library["searched"].clear()
    _ask(owner, {"query": "What about refunds?", "session_id": session_id})
    assert set(library["searched"]) == {"lease", "policy"}


def test_an_empty_or_unknown_collection_never_falls_back_to_the_whole_library(library):
    owner = library["owner"]
    cid = _collection(owner, [])
    answer, _, sources = _ask(owner, {"query": "How much notice must the tenant give?", "collection_id": cid})
    assert "no documents yet" in answer and sources == [] and library["searched"] == []
    r = client.post("/api/chat/", json={"query": "anything", "collection_id": "not-mine"}, headers={"X-Client-Id": owner})
    assert r.status_code == 404
    other = _collection(str(uuid.uuid4()), [])
    assert client.post("/api/chat/", json={"query": "x", "collection_id": other}, headers={"X-Client-Id": owner}).status_code == 404


def test_a_newcomer_is_answered_from_the_samples(monkeypatch):
    """No documents of their own yet: the samples are the library. With one of their own, samples stay out."""
    from services import library_search
    from services.demo import DEMO_CLIENT

    sample, mine, owner = str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())
    looked_in: list = []
    monkeypatch.setattr(library_search, "search", lambda docs, q, **k: looked_in.append({d.id for d in docs}) or [])
    monkeypatch.setattr(chat.web_lookup, "gap", lambda *a, **k: None)
    db = SessionLocal()
    try:
        db.add(Document(id=sample, filename="sample.txt", file_type="txt", status="indexed", client_id=DEMO_CLIENT))
        db.commit()
        _ask(owner, {"query": "What was the revenue in the third quarter?"})
        assert sample in looked_in[-1]
        db.add(Document(id=mine, filename="mine.pdf", file_type="pdf", status="indexed", client_id=owner))
        db.commit()
        _ask(owner, {"query": "What was the revenue in the third quarter?"})
        assert looked_in[-1] == {mine}
    finally:
        db.query(Document).filter(Document.id.in_([sample, mine])).delete()
        db.commit()
        db.close()
