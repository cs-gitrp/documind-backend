"""Phase 5 (Do and trust): D1 actions and deadlines. LLM calls are faked; precision lives in evals/actions."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import actions, artifacts, jobs, structured

init_db()
H = {"X-Client-Id": "do-client"}
CHUNKS = ["The tenant must pay rent by 1 July 2026. The landlord shall repair the roof within 30 days of notice.",
          "Background: the building was built in 1990 and has twelve units.",
          "Action items: Priya will send the revised budget by 15 June. The renewal notice is due on 2026-09-30."]


@pytest.mark.parametrize("text,expected", [
    ("1 July 2026", ("2026-07-01", "exact")),
    ("July 1st, 2026", ("2026-07-01", "exact")),
    ("2026-09-30", ("2026-09-30", "exact")),
    ("within 30 days of notice", (None, "relative")),
    ("15 June", (None, "no_year")),
    ("31 February 2026", (None, "none")),
    ("next quarter", (None, "none")),
])
def test_dates_are_normalised_only_when_unambiguous(text, expected):
    assert actions.normalise_date(text) == expected


@pytest.mark.parametrize("text", [
    "Lena will circulate the draft agenda by Friday.",
    "Marco will chase the vendor for a quote by the next review.",
    "Updated figures are expected by 9 March.",
])
def test_commitments_with_a_time_are_candidates(text):
    assert actions._CUE.search(text)


def test_only_passages_with_obligation_language_are_read():
    chunks = [{"chunk": c, "page": i + 1, "chunk_id": i} for i, c in enumerate(CHUNKS)]
    assert [c["chunk_id"] for c in actions.candidates(chunks)] == [0, 2]


def _doc(tmp_path, monkeypatch) -> str:
    import config

    doc_id = str(uuid.uuid4())
    (tmp_path / f"{doc_id}_meta.json").write_text(json.dumps({"chunks": CHUNKS, "pages": [1, 2, 3]}))
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    db = SessionLocal()
    db.add(Document(id=doc_id, filename="lease, final.pdf", file_type="pdf", status="indexed", client_id=H["X-Client-Id"]))
    db.commit()
    db.close()
    return doc_id


def _fake(items):
    return lambda *a, **k: structured.Result(data=actions.Items(items=items), verified=True)


def test_actions_artifact_and_calendar(monkeypatch, tmp_path):
    doc_id = _doc(tmp_path, monkeypatch)
    monkeypatch.setattr(jobs, "submit", lambda artifact_id, build: jobs.run(artifact_id, build))
    items = [actions.Item(kind="deadline", text="Renewal notice is due", due="2026-09-30", cites=[2], support="yes"),
             actions.Item(kind="obligation", who="The tenant", text="Pay rent", due="1 July 2026", cites=[1], support="yes"),
             actions.Item(kind="obligation", who="The landlord", text="Repair the roof", due="within 30 days of notice", cites=[1]),
             actions.Item(kind="todo", who="Priya", text="Send the revised budget", due="15 June", cites=[2]),
             actions.Item(kind="deadline", text="Invented deadline", due="1 January 2030", cites=[1]),       # not in the text
             actions.Item(kind="obligation", who="The tenant", text="Pay rent", due="1 July 2026", cites=[1])]  # duplicate
    monkeypatch.setattr(structured, "generate", _fake(items))
    db = SessionLocal()
    row = artifacts.request(db, db.query(Document).get(doc_id), "actions", {})
    db.refresh(row)
    out = json.loads(row.payload)
    db.close()
    got = [(i["text"], i["date"], i["date_status"]) for i in out["items"]]
    assert got == [("Pay rent", "2026-07-01", "exact"), ("Renewal notice is due", "2026-09-30", "exact"),
                   ("Repair the roof", None, "relative"), ("Send the revised budget", None, "no_year")]
    assert out["stats"]["dropped_due_not_in_text"] == 1 and out["stats"]["candidates"] == 2

    r = TestClient(app).get(f"/api/documents/{doc_id}/actions.ics", headers=H)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/calendar")
    assert 'filename="lease-final-actions.ics"' in r.headers["content-disposition"]
    ics = r.text
    assert ics.count("BEGIN:VEVENT") == 2 and "DTSTART;VALUE=DATE:20260701" in ics and "DTEND;VALUE=DATE:20260702" in ics
    assert all(len(line.encode()) <= 75 for line in ics.split("\r\n"))                        # RFC 5545 folding
    assert "\, final" in ics.replace("\r\n ", "")                                               # commas escaped
    # Someone else can't download it.
    assert TestClient(app).get(f"/api/documents/{doc_id}/actions.ics", headers={"X-Client-Id": "stranger"}).status_code == 404


def test_unverified_windows_never_reach_the_checklist(monkeypatch, tmp_path):
    doc_id = _doc(tmp_path, monkeypatch)
    item = actions.Item(kind="deadline", text="Pay rent", due="1 July 2026", cites=[1])
    monkeypatch.setattr(structured, "generate", lambda *a, **k: structured.Result(data=actions.Items(items=[item]), verified=False))
    with pytest.raises(jobs.UserFacingError):
        actions.build(doc_id, lambda *a, **k: None)


# ── R2 coverage and confidence ──

from services import coverage  # noqa: E402


@pytest.mark.parametrize("q,parts", [
    ("What was revenue in Q3, and how fast did it grow?", ["What was revenue in Q3", "how fast did it grow"]),
    ("What is the rent? When is it due?", ["What is the rent", "When is it due"]),
    ("What is risk tolerance?", ["What is risk tolerance"]),
    ("Compare the gold and silver plans", ["Compare the gold and silver plans"]),
])
def test_questions_split_into_parts(q, parts):
    assert coverage.split_parts(q) == parts


def test_coverage_marks_the_part_the_answer_says_is_missing():
    answer = ("Northwind's revenue in Q3 2026 was 48.2 million dollars [1]. "
              "The document does not say how many employees the company had at the end of the quarter.")
    out = coverage.coverage("What was revenue in Q3, and how many employees did the company have?", answer)
    assert [p["status"] for p in out] == ["covered", "not_covered"]
    assert coverage.coverage("What was revenue?", answer) is None                       # one part: no chips


def test_confidence_stays_hidden_until_it_beats_the_baseline(monkeypatch):
    sources = [{"rerank_score": 0.9}]
    good = {"x": [0.0, 0.5], "p": [0.4, 0.95], "beats_baseline": True}
    monkeypatch.setattr(coverage, "_table", lambda: good)
    c = coverage.confidence("Revenue was 48.2 million dollars [1].", sources)
    assert c["level"] == "high" and c["p"] == 0.95 and "every sentence cites a passage" in c["reasons"]
    monkeypatch.setattr(coverage, "_table", lambda: {**good, "beats_baseline": False})
    assert coverage.confidence("Revenue was 48.2 million dollars [1].", sources) is None


def test_isotonic_fit_is_monotonic():
    from evals.confidence.fit import isotonic

    t = isotonic([0.1, 0.2, 0.3, 0.4, 0.5], [1.0, 0.0, 0.5, 1.0, 1.0])
    assert t["p"] == sorted(t["p"]) and t["p"][0] == 0.5 and coverage.calibrated(0.45, t) == 1.0


def test_chat_sends_and_saves_coverage(monkeypatch, tmp_path):
    import routers.chat as chat

    doc_id = _doc(tmp_path, monkeypatch)
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: [{"chunk": CHUNKS[0], "page": 1, "chunk_id": 0, "rerank_score": 0.9, "rrf_score": 0.02}])
    monkeypatch.setattr(chat, "stream_response", lambda m, t: iter(["The tenant must pay rent by 1 July 2026 [1]. ",
                                                                    "The document does not mention a pet policy."]))
    c = TestClient(app)
    body = c.post("/api/chat/", json={"query": "When is rent due, and what is the pet policy?", "document_id": doc_id},
                  headers=H).text
    cov = json.loads(body.split("⟦coverage ", 1)[1].split("⟧", 1)[0])
    assert [p["status"] for p in cov["parts"]] == ["covered", "not_covered"] and cov["confidence"] is None
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]
    assert c.get(f"/api/chat/sessions/{sid}", headers=H).json()[-1]["coverage"]["parts"][1]["status"] == "not_covered"


# ── C3 answer cache ──

from services import answer_cache  # noqa: E402


@pytest.mark.parametrize("a,b", [
    ("What was revenue in Q3?", "What was revenue in Q4?"),
    ("What was revenue in the third quarter?", "What was revenue in the fourth quarter?"),
    ("Who is covered by the policy?", "Who is not covered by the policy?"),
    ("Which risk is the highest?", "Which risk is the lowest?"),
    ("What can make measurement difficult?", "What cannot make measurement difficult?"),
    ("Who supplies the data?", "Who else supplies the data?"),
    ("What is the trait behind all other traits?", "What other trait is behind all other traits?"),
])
def test_signature_separates_near_misses(a, b):
    assert answer_cache.signature(a) != answer_cache.signature(b)


def test_store_lookup_and_forget():
    doc = str(uuid.uuid4())
    key = answer_cache.settings_key("rag", "balanced", "en", "standard", False, False)
    answer_cache.store(doc, "What was Northwind's revenue in Q3 2026?", key, "48.2 million dollars [1].", [{"chunk_id": 0}])
    hit = answer_cache.lookup(doc, "What was the revenue of Northwind in Q3 2026?", key)
    assert hit and hit["answer"] == "48.2 million dollars [1]." and hit["similarity"] >= answer_cache.SIMILARITY
    assert answer_cache.lookup(doc, "What was Northwind's revenue in Q4 2026?", key) is None        # different quarter
    other = answer_cache.settings_key("rag", "balanced", "en", "simple", False, False)
    assert answer_cache.lookup(doc, "What was Northwind's revenue in Q3 2026?", other) is None       # other reading level
    assert answer_cache.forget(doc) == 1 and answer_cache.lookup(doc, "What was Northwind's revenue in Q3 2026?", key) is None


def test_second_identical_question_is_answered_from_the_cache(monkeypatch, tmp_path):
    import routers.chat as chat

    doc_id = _doc(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: [{"chunk": CHUNKS[0], "page": 1, "chunk_id": 0, "rerank_score": 0.9, "rrf_score": 0.02}])

    def llm(messages, temperature):
        calls.append(1)
        return iter(["The tenant must pay rent by 1 July 2026 [1]."])

    monkeypatch.setattr(chat, "stream_response", llm)
    c = TestClient(app)
    first = c.post("/api/chat/", json={"query": "When must the tenant pay rent?", "document_id": doc_id}, headers=H).text
    second = c.post("/api/chat/", json={"query": "When must the tenant pay the rent?", "document_id": doc_id}, headers=H).text
    assert "⟦cached" not in first and "⟦cached" in second and len(calls) == 1
    assert "1 July 2026 [1]" in second and '"cached": true' in second
    # A follow-up in the same conversation is never served from the cache.
    sid = second.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]
    third = c.post("/api/chat/", json={"query": "When must the tenant pay rent?", "document_id": doc_id, "session_id": sid},
                   headers=H).text
    assert "⟦cached" not in third


# ── R3 contradiction and gap finder ──

from services import consistency  # noqa: E402


def _chunks(texts):
    return [{"chunk": t, "page": i + 1, "chunk_id": i} for i, t in enumerate(texts)]


def test_numbers_and_gaps_are_found_without_a_model():
    ch = _chunks(["Intro text here. Three risks were flagged. First, cloud. Second, hiring. Third, rules. Fourth, costs.",
                  "Of total revenue, 61% came from Atlas and 52% came from services. More text follows here.",
                  "The appeal process is described in Appendix Q. Section 2 covers fees.",
                  "2 Fees\nFees are due monthly. See Section 2, Fees for details. Under section 2005(d) of title 10 nothing applies."])
    found = consistency.number_findings(ch) + consistency.gap_findings(ch, [])
    kinds = sorted((f["kind"], f["summary"]) for f in found)
    assert ("numbers", "Says Three risks, then lists 4") in kinds
    assert ("numbers", "Shares in one statement add up to 113%") in kinds
    assert ("gap", "Refers to appendix Q, which the document doesn't contain") in kinds
    assert not any("section 2" in s.lower() for _, s in kinds)                     # heading exists / external law


def test_numbers_ignore_labels():
    assert consistency._numbers("Revenue grew 18 percent to 48.2 million; see Table 3, MEASURE 2.11 and page 12.") == ["18%", "48.2"]


def test_statement_rules():
    assert consistency.why_suspicious("Revenue grew 18 percent in the third quarter of the year.",
                                      "Revenue grew 25 percent in the third quarter of the year.") == "different numbers for the same thing"
    assert consistency.why_suspicious("The policy is not available to new customers this year.",
                                      "The policy is available to new customers this year.") == "one says the opposite (negation)"
    assert consistency.why_suspicious("Revenue grew in the third quarter.", "Headcount grew in the third quarter.") is None


def test_running_headers_and_overlap_fragments_are_not_sentences():
    header = "ACME Report 2026 Confidential Draft"
    bodies = ["carried over text. Cloud costs fell sharply after the July migration to reserved compute. Then a cut",
              "half a line. Hiring slowed across the data engineering team for most of the quarter. Leftover bit",
              "tail of a line. Customer churn concentrated in the legacy starter plan this quarter. Partial words",
              "continued text. The audit found two minor control gaps in vendor onboarding. Trailing piece",
              "ending words. Regional sales grew faster than expected in northern markets. Another stub",
              "more spill. The board approved a larger research budget for the next year. Final fragment"]
    ch = _chunks([f"{header} {i} {b}" for i, b in enumerate(bodies)])
    texts = [s["text"] for s in consistency.sentences(ch)]
    assert not any("Confidential" in t for t in texts) and not any("fragment" in t.lower() for t in texts)
    assert any("churn concentrated in the legacy starter plan" in t for t in texts)


def test_confirmation_keeps_only_confirmed_pairs(monkeypatch):
    import services.llm_router as router

    cands = [{"a": {"text": "A grew 18%.", "chunk_id": 0, "page": 1}, "b": {"text": "A grew 25%.", "chunk_id": 5, "page": 4},
              "similarity": 0.95, "rule": "different numbers for the same thing"},
             {"a": {"text": "Tier 1 is unaware.", "chunk_id": 1, "page": 2}, "b": {"text": "Tier 3 is aware.", "chunk_id": 6, "page": 5},
              "similarity": 0.9, "rule": "one says the opposite (negation)"}]
    reply = json.dumps({"results": [{"id": 1, "contradiction": True, "explanation": "Two growth rates for the same quarter."},
                                    {"id": 2, "contradiction": False, "explanation": "Different tiers."}]})
    monkeypatch.setattr(router, "complete", lambda *a, **k: (reply, None))
    out = consistency.confirm(cands)
    assert len(out) == 1 and out[0]["summary"] == "Two growth rates for the same quarter." and len(out[0]["cites"]) == 2


# ── D2 templates ──

from services import templates  # noqa: E402


def test_every_template_file_is_valid():
    cat = templates.catalogue()
    assert {t["id"] for t in cat} == {"contract_review", "paper_digest", "meeting_actions", "policy_summary"}
    assert all(t["sections"] for t in cat)
    assert templates.check_params({"template": "contract_review"}) is None
    assert templates.check_params({"template": "nope"}) and templates.check_params({}) and \
        templates.check_params({"template": "contract_review", "x": "1"})


def test_template_sections_are_found_not_found_or_unavailable(monkeypatch, tmp_path):
    from services import retrieval

    doc_id = _doc(tmp_path, monkeypatch)
    monkeypatch.setattr(jobs, "submit", lambda artifact_id, build: jobs.run(artifact_id, build))
    hit = [{"chunk": CHUNKS[1], "page": 2, "chunk_id": 1, "rerank_score": 0.05},
           {"chunk": CHUNKS[0], "page": 1, "chunk_id": 0, "rerank_score": 0.9}]      # score order

    def search(doc, q, **k):
        return [] if "parties" in q.lower() else hit
    monkeypatch.setattr(retrieval, "retrieve_hybrid", search)
    read = []

    def gen(schema, task, passages, **k):
        read.append([p["chunk_id"] for p in passages])
        if "Section: Payment" in task:
            pts = [templates.Point(text="The tenant must pay rent by 1 July 2026.", cites=[1], support="yes"),
                   templates.Point(text="the tenant must pay rent by 1 July 2026.", cites=[1], support="yes")]   # duplicate
            return structured.Result(data=templates.SectionItems(items=pts), verified=True)
        if "Section: Termination" in task:
            raise structured.StructuredError("the language model is unavailable right now")
        if "Section: Risks" in task:   # items came back but none could be checked: never shown
            return structured.Result(data=templates.SectionItems(items=[templates.Point(text="x", cites=[1])]), verified=False)
        return structured.Result(data=templates.SectionItems(items=[]), verified=True, dropped_unsupported=1)
    monkeypatch.setattr(structured, "generate", gen)

    c = TestClient(app)
    assert c.post(f"/api/documents/{doc_id}/artifacts/template", json={"template": "nope"}, headers=H).status_code == 400
    r = c.post(f"/api/documents/{doc_id}/artifacts/template", json={"template": "contract_review"}, headers=H)
    assert r.status_code == 200, r.text
    out = r.json()["payload"]
    by = {s["id"]: s for s in out["sections"]}
    assert by["parties"]["status"] == "not_found" and by["parties"]["reason"] == "no passage matches this section"
    assert by["payment"]["status"] == "found" and len(by["payment"]["items"]) == 1
    assert by["payment"]["items"][0]["cites"] == [{"chunk_id": 0, "page": 1}]
    assert by["term"]["status"] == "not_found" and "checked" in by["term"]["reason"]
    assert by["termination"]["status"] == "unavailable" and by["risks"]["status"] == "unavailable"
    assert all(ids == [0, 1] for ids in read)                                    # document order
    assert out["stats"] == {"found": 1, "not_found": 3, "unavailable": 2}
    md = out["markdown"]
    assert md.startswith("# Contract review: lease, final.pdf") and "- The tenant must pay rent by 1 July 2026. (p. 1)" in md
    assert "_Not found in this document._" in md and "_Could not be checked right now._" in md
    # Fetched by params; the catalogue lists the templates.
    got = c.get(f"/api/documents/{doc_id}/artifacts/template", params={"template": "contract_review"}, headers=H).json()
    assert got["status"] == "ready"
    assert any(t["id"] == "paper_digest" for t in c.get("/api/templates").json())


def test_template_fails_cleanly_when_no_section_can_be_checked(monkeypatch, tmp_path):
    from services import retrieval

    doc_id = _doc(tmp_path, monkeypatch)
    monkeypatch.setattr(retrieval, "retrieve_hybrid", lambda *a, **k: [{"chunk": CHUNKS[0], "page": 1, "chunk_id": 0, "rerank_score": 0.9}])
    monkeypatch.setattr(structured, "generate", lambda *a, **k: (_ for _ in ()).throw(structured.StructuredError("busy")))
    with pytest.raises(jobs.UserFacingError):
        templates.build(doc_id, "x.pdf", "meeting_actions", lambda *a, **k: None)
