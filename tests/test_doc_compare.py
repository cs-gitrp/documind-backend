"""2.1 cross-document compare (services/doc_compare.py): pairing, the side-citation contract, absence checks,
and who may compare what."""

import json
import uuid

from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import doc_compare as dc
from services import jobs, structured

init_db()
client = TestClient(app)

LEAVE = "Employees receive 20 days of paid annual leave each calendar year, and unused days expire on 31 March."
SICK = "Sick leave is paid in full for up to 10 working days per year with a doctor's note after the third day."
REMOTE = "Staff may work remotely up to two days per week with their manager's approval."
EXPENSES = "Travel expenses are reimbursed within 30 days of submitting receipts through the finance portal."
PARKING = "The office car park is free for employees who arrive before 9am and register their vehicle."
GYM = "Every employee receives a monthly gym allowance of 40 euros paid with salary."


def _chunks(texts):
    return [{"chunk": t, "page": i + 1, "chunk_id": i} for i, t in enumerate(texts)]


A = _chunks([LEAVE, SICK, REMOTE, EXPENSES, PARKING])
B = _chunks([LEAVE.replace("20 days", "25 days"), SICK, REMOTE.replace("two days", "three days"), EXPENSES, GYM])


def test_pairs_keep_only_passages_that_differ():
    va, vb = dc._embed([c["chunk"] for c in A]), dc._embed([c["chunk"] for c in B])
    found, alone_a, alone_b = dc.pairs(A, B, va, vb)
    assert sorted((i, j) for i, j, _ in found) == [(0, 0), (2, 2)]      # sick leave and expenses are the same text
    assert alone_a == [4] and alone_b == [4]                            # parking only in A, gym only in B
    va2 = dc._embed([c["chunk"] for c in A])
    assert dc.pairs(A, A, va2, va2)[0] == []


def test_same_allows_shifted_chunk_boundaries():
    a = _chunks([f"{LEAVE} {SICK}", REMOTE])
    b = _chunks([LEAVE, f"{SICK} {REMOTE}"])
    assert dc._same(a, 0, b, 0) and dc._same(a, 1, b, 1)
    assert not dc._same(A, 0, B, 0)


def _model(rows):
    def complete(role, messages, **k):
        return json.dumps({"rows": rows}), type("C", (), {"provider": "test", "model": "m"})()
    return complete


def test_rows_are_kept_only_with_their_own_documents_citations(monkeypatch):
    # short documents go in one call: A = [leave, remote, parking] (1-3), B = [leave', remote', gym] (4-6)
    rows = [
        {"topic": "Annual leave", "kind": "differs", "a": {"text": "20 days of paid leave.", "cites": [1]},
         "b": {"text": "25 days of paid leave.", "cites": [4]}, "difference": "B gives five more days."},
        {"topic": "Remote work", "kind": "differs", "a": {"text": "Two remote days.", "cites": [4]},       # A cites B's passage
         "b": {"text": "Three remote days.", "cites": [5]}, "difference": "B allows one more day."},
        {"topic": "Invented", "kind": "differs", "a": {"text": "Something.", "cites": []},                  # no cites
         "b": {"text": "Else.", "cites": [5]}, "difference": "Made up."},
        {"topic": "Wrong kind", "kind": "only_a", "a": None, "b": {"text": "25 days.", "cites": [4]}, "difference": "x"},
    ]
    monkeypatch.setattr(structured, "complete", _model(rows))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    out = dc.compare(A, B, "Handbook 2025.pdf", "Handbook 2026.pdf")
    topics = {r["topic"]: r for r in out["rows"]}
    assert "Remote work" not in topics and "Invented" not in topics
    leave = topics["Annual leave"]
    assert leave["a"]["cites"][0]["doc"] == "a" and leave["b"]["cites"][0]["doc"] == "b" and leave["kind"] == "differs"
    assert topics["Wrong kind"]["kind"] == "only_b"                       # the kind follows the sides actually given
    assert out["stats"]["pairs"] == 2 and out["stats"]["verified"] is True


def test_unsupported_sides_and_covered_absences_are_dropped(monkeypatch):
    rows = [
        {"topic": "Annual leave", "kind": "differs", "a": {"text": "20 days.", "cites": [1]},
         "b": {"text": "25 days.", "cites": [4]}, "difference": "More leave."},
        {"topic": "Sick leave", "kind": "only_a", "a": {"text": SICK, "cites": [1]}, "b": None,      # B has this text too
         "difference": "Only A pays sick leave."},
        {"topic": "Parking", "kind": "only_a", "a": {"text": PARKING, "cites": [3]}, "b": None,
         "difference": "Only A offers free parking."},
    ]
    monkeypatch.setattr(structured, "complete", _model(rows))
    def verify(items, passages):
        return ["no" if "20 days" in text else "yes" for text, _ in items]
    monkeypatch.setattr(structured, "verify_statements", verify)
    out = dc.compare(A, B, "A", "B")
    topics = {r["topic"]: r for r in out["rows"]}
    assert "Annual leave" not in topics                                   # A's side was judged unsupported
    assert "Sick leave" not in topics                                     # B does say it: not a difference
    assert topics["Parking"]["closest"]["doc"] == "b" and topics["Parking"]["closest"]["similarity"] < dc.SAME_AS


def test_a_point_the_other_document_makes_in_its_own_words_is_not_one_sided(monkeypatch):
    rows = [{"topic": "Parking", "kind": "only_a", "a": {"text": PARKING, "cites": [3]}, "b": None, "difference": "Only A offers parking."},
            {"topic": "Remote work", "kind": "only_a", "a": {"text": "Two days of remote work.", "cites": [2]}, "b": None, "difference": "Only A."}]
    monkeypatch.setattr(structured, "complete", _model(rows))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages: ["yes" if "remote" in t else "no" for t, _ in items])
    assert [r["topic"] for r in dc.compare(A, B, "A", "B")["rows"]] == ["Parking"]


def test_a_passage_that_is_only_somewhat_like_the_other_document_is_still_shown():
    import numpy as np

    # 0.49 is neither a match (0.55) nor alone (0.42): it used to be left out without a word
    va, vb = np.array([[1.0, 0.0]], dtype=np.float32), np.array([[0.8, 0.6], [0.49, 0.8717]], dtype=np.float32)
    found, alone_a, alone_b = dc.pairs(A[:1], B[2:4], va, vb)
    assert {j for _, j, _ in found} | set(alone_b) == {0, 1}


def test_a_failed_comparison_is_never_reported_as_no_differences(monkeypatch):
    import pytest

    monkeypatch.setattr(dc, "RETRY_WAIT", 0)

    def busy(*a, **k):
        raise dc.StructuredError("the model did not return valid Comparison data")
    monkeypatch.setattr(dc, "generate", busy)
    with pytest.raises(jobs.UserFacingError, match="busy"):
        dc.compare(A, B, "A", "B")


def test_a_topic_compares_the_closest_passages(monkeypatch):
    seen = []

    def complete(role, messages, **k):
        seen.append(messages[-1]["content"])
        return json.dumps({"rows": []}), type("C", (), {"provider": "t", "model": "m"})()
    monkeypatch.setattr(structured, "complete", complete)
    out = dc.compare(A, B, "A", "B", topic="remote work")
    assert out["rows"] == [] and len(seen) == 1 and "remote work" in seen[0] and "three days" in seen[0]


# ── The artifact: who may compare what ──

def _doc(owner, name):
    with SessionLocal() as db:
        d = Document(id=str(uuid.uuid4()), filename=name, file_type="txt", file_size=10, status="indexed", client_id=owner)
        db.add(d)
        db.commit()
        return d.id


def test_only_your_own_documents_or_samples_can_be_compared(monkeypatch):
    import services.brief as brief

    monkeypatch.setattr(jobs, "submit", lambda artifact_id, build: jobs.run(artifact_id, build))
    monkeypatch.setattr(brief, "load_chunks", lambda doc_id, index_dir=None: A if doc_id == mine else B)
    monkeypatch.setattr(structured, "complete", _model([
        {"topic": "Annual leave", "kind": "differs", "a": {"text": "20 days.", "cites": [1]},
         "b": {"text": "25 days.", "cites": [4]}, "difference": "B gives more."}]))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    me, them = str(uuid.uuid4()), str(uuid.uuid4())
    mine, mine2, theirs = _doc(me, "2025.txt"), _doc(me, "2026.txt"), _doc(them, "secret.txt")
    h = {"X-Client-Id": me}

    r = client.post(f"/api/documents/{mine}/artifacts/compare", json={"with": theirs}, headers=h)
    assert r.json()["status"] == "failed" and "can't be compared" in r.json()["error"]
    assert client.post(f"/api/documents/{mine}/artifacts/compare", json={"with": mine}, headers=h).json()["status"] == "failed"
    assert client.post(f"/api/documents/{mine}/artifacts/compare", json={}, headers=h).status_code == 400

    r = client.post(f"/api/documents/{mine}/artifacts/compare", json={"with": mine2}, headers=h)
    assert r.status_code == 200, r.text
    p = r.json()["payload"]
    assert p["a"]["filename"] == "2025.txt" and p["b"]["filename"] == "2026.txt"
    assert any(row["topic"] == "Annual leave" for row in p["rows"])
    assert client.get(f"/api/documents/{mine}/artifacts/compare?with={mine2}", headers={"X-Client-Id": them}).status_code == 404


def test_near_copies_are_compared_sentence_by_sentence(monkeypatch):
    import services.llm_router as router

    a = _chunks([f"{LEAVE} {SICK}", f"{REMOTE} {EXPENSES}", PARKING])
    b = _chunks([f"{LEAVE.replace('20 days', '25 days')} {SICK}",
                 f"{REMOTE.replace('Staff may work', 'Staff can work')} {EXPENSES}", PARKING])

    def model(role, messages, **k):
        n = messages[0]["content"].count("\n   OLD:")
        return json.dumps({"results": [{"id": i, "material": False, "explanation": f"note {i}"} for i in range(1, n + 1)]}), None
    monkeypatch.setattr(router, "complete", model)
    out = dc.compare(a, b, "A", "B")
    assert out["stats"]["mode"] == "near_copy" and out["stats"]["shared_sentences"] >= dc.NEAR_COPY
    # the leave change is a number change (always material); "may" -> "can" is a duty-word change, also kept
    assert len(out["rows"]) == 2
    leave = out["rows"][0]
    assert leave["kind"] == "differs" and "25 days" in leave["b"]["text"] and leave["a"]["cites"] == [{"doc": "a", "chunk_id": 0, "page": 1}]


def test_two_differences_in_one_pair_of_passages_are_both_kept():
    def row(a, b):
        return {"kind": "differs", "a": {"text": a, "cites": [{"chunk_id": 1}]}, "b": {"text": b, "cites": [{"chunk_id": 2}]}}
    margin, churn = row("Gross margin rose to 72 percent.", "Gross margin fell to 72 percent."), row("Churn was 2.4 percent.", "Churn was 4 percent.")
    again = row("The gross margin rose to 72 percent.", "Gross margin fell to 72 percent.")
    assert dc._dedupe([margin, churn, again]) == [margin, churn]


def test_a_reworded_sentence_is_dropped_even_beside_a_real_change(monkeypatch):
    from services import versions

    a = _chunks(["The framework is designed to help organisations of every size manage their risks. "
                 "Ideally the framework will be used alongside the other risks of the enterprise."])
    b = _chunks(["The framework is designed to assist organisations of every size manage their risks. "
                 "Ideally the framework may be used alongside the other risks of the enterprise."])

    def review(changes, report=None):
        for ch in changes:
            ch.material = False
        return len(changes), []

    monkeypatch.setattr(versions, "review", review)
    cite = [{"doc": "a", "chunk_id": 0, "page": 1}]

    def row(old, new):
        return {"topic": "t", "kind": "differs", "difference": "d",
                "a": {"text": old, "cites": cite}, "b": {"text": new, "cites": [{**cite[0], "doc": "b"}]}}

    rows = [row("The framework is designed to help organisations manage their risks.",        # quotes may leave words out
                "The framework is designed to assist organisations manage their risks."),
            row("Ideally the framework will be used alongside the other risks of the enterprise.",
                "Ideally the framework may be used alongside the other risks of the enterprise.")]
    a_text = dc._flat(a[0]["chunk"])
    b_text = dc._flat(b[0]["chunk"])
    kept, same, reworded = dc._grounded(rows, a, b, a_text, b_text)
    assert reworded == 1 and same == 0
    assert [r["a"]["text"] for r in kept] == [rows[1]["a"]["text"]]


def test_a_batch_too_big_for_the_model_is_split_in_two(monkeypatch):
    topics = ["holiday", "pension", "laptop", "parking", "canteen", "training", "uniform", "travel", "bonus", "mentor"]
    a = _chunks([f"The {t} rule says staff get {i + 2} units of {t} support each year from the office." for i, t in enumerate(topics)])
    b = _chunks([f"The {t} rule says staff get {i + 3} units of {t} support each year from the office." for i, t in enumerate(topics)])
    monkeypatch.setattr(dc, "RETRY_WAIT", 0)
    monkeypatch.setattr(dc, "pairs", lambda a_all, b_all, va, vb: ([(i, i, 0.9) for i in range(len(a_all))], [], []))
    sizes = []

    def run(pa, pb, a_name, b_name, topic, hints=""):
        sizes.append(len(pa))
        if len(pa) > 4:                        # an answer this long runs out of the model's output budget
            raise dc.StructuredError("the model did not return valid Comparison data")
        return [], ["m"], True
    monkeypatch.setattr(dc, "_run", run)
    out = dc.compare(a, b, "A", "B", allow_near_copy=False)
    assert out["stats"]["batches_failed"] == 0
    assert sorted(s for s in sizes if s <= 4) == [2, 4, 4]      # 10 pairs: 8 (failed twice, split 4 + 4) and 2
