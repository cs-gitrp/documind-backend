"""2.1 cross-document compare (services/doc_compare.py): pairing, the side-citation contract, absence checks,
and who may compare what."""

import json
import re
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import doc_compare as dc
from services import jobs, structured

init_db()
client = TestClient(app)


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    """A busy model is retried a minute later in the app; not in tests."""
    monkeypatch.setattr(dc, "RETRY_WAIT", 0)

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


CLAIM_LINE = re.compile(r'^(\d+)\. "[^"]*" says: (.*) \| other document: "[^"]*", passages (\d+)-(\d+)\s*$', re.M)


def _model(rows, recheck=None, same=None):
    """A stand-in model. The comparison gets `rows`. The second look on one-sided rows asks recheck(claim text,
    (first, last) passage number) for its verdict (None: no answer); the same-fact check asks same(text, text)."""
    def complete(role, messages, **k):
        prompt = messages[-1]["content"]
        if "said to be missing from the other" in prompt:
            found = [(int(n), t, (int(lo), int(hi))) for n, t, lo, hi in CLAIM_LINE.findall(prompt)]
            out = {"items": [{"id": n, **got} for n, t, span in found if recheck and (got := recheck(t, span))]}
        elif "were reported as" in prompt:
            texts = re.findall(r"<<<PASSAGE \[\d+\][^\n]*\n(.*)", prompt)
            out = {"items": [{"id": n + 1, "same": bool(same and same(texts[2 * n], texts[2 * n + 1]))}
                             for n in range(len(texts) // 2)]}
        else:
            out = {"rows": rows}
        return json.dumps(out), type("C", (), {"provider": "test", "model": "m"})()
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
    monkeypatch.setattr(structured, "complete", _model(rows, lambda text, span: {"verdict": "same" if text == SICK else "absent"}))
    def verify(items, passages):
        return ["no" if "20 days" in text else "yes" for text, _ in items]
    monkeypatch.setattr(structured, "verify_statements", verify)
    monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages: ["yes"] * len(items))
    out = dc.compare(A, B, "A", "B")
    topics = {r["topic"]: r for r in out["rows"]}
    assert "Annual leave" not in topics                                   # A's side was judged unsupported
    assert "Sick leave" not in topics                                     # B does say it: not a difference
    assert topics["Parking"]["closest"]["doc"] == "b" and topics["Parking"]["closest"]["similarity"] < dc.SAME_AS


def test_a_point_the_other_document_makes_in_its_own_words_is_not_one_sided(monkeypatch):
    rows = [{"topic": "Parking", "kind": "only_a", "a": {"text": PARKING, "cites": [3]}, "b": None, "difference": "Only A offers parking."},
            {"topic": "Remote work", "kind": "only_a", "a": {"text": "Two days of remote work.", "cites": [2]}, "b": None, "difference": "Only A."}]
    checked = []

    def strict(items, passages):
        checked.extend(items)
        return ["yes"] * len(items)
    monkeypatch.setattr(structured, "complete", _model(rows, lambda text, span: {"verdict": "same" if "remote" in text else "absent",
                                                                                 "same_cites": [span[0]]}))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    monkeypatch.setattr(structured, "llm_verify_statements", strict)
    assert [r["topic"] for r in dc.compare(A, B, "A", "B")["rows"]] == ["Parking"]
    assert [t for t, _ in checked] == ["Two days of remote work."]          # only the "same" verdict is put to the check


def test_a_same_verdict_without_proof_keeps_the_row(monkeypatch):
    # the quick verdict said "same" about 50,000 against 25,000; the strict check doesn't back it, so the row stays
    rows = [{"topic": "Remote work", "kind": "only_a", "a": {"text": "Two days of remote work.", "cites": [2]}, "b": None, "difference": "Only A."}]
    monkeypatch.setattr(structured, "complete", _model(rows, lambda text, span: {"verdict": "same"}))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    for labels in (["no"], ["partial"], None):                          # None: the checker is unavailable
        monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages, labels=labels: labels)
        assert [r["topic"] for r in dc.compare(A, B, "A", "B")["rows"]] == ["Remote work"]


def test_a_one_sided_row_the_other_document_answers_differently_becomes_a_difference(monkeypatch):
    # "only A allows remote work" was wrong: B covers it, with three days instead of two
    rows = [{"topic": "Remote work", "kind": "only_a", "a": {"text": "Two remote days a week.", "cites": [2]}, "b": None,
             "difference": "Only A allows remote work."}]
    def recheck(text, span):
        return {"verdict": "differs", "other": {"text": "Three remote days a week.", "cites": [span[0], 99]},
                "difference": "B allows one more day."}
    monkeypatch.setattr(structured, "complete", _model(rows, recheck))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    [row] = dc.compare(A, B, "A", "B")["rows"]
    assert row["kind"] == "differs" and row["difference"] == "B allows one more day."
    assert row["a"]["text"] == "Two remote days a week." and row["a"]["cites"][0]["doc"] == "a"
    assert row["b"]["text"] == "Three remote days a week." and [c["doc"] for c in row["b"]["cites"]] == ["b"]   # 99 isn't its passage


def test_a_difference_the_other_document_doesnt_back_leaves_the_row_as_it_was(monkeypatch):
    rows = [{"topic": "Parking", "kind": "only_a", "a": {"text": PARKING, "cites": [3]}, "b": None, "difference": "Only A."}]
    unbacked = lambda text, span: {"verdict": "differs", "other": {"text": "Parking costs 5 euros.", "cites": [span[0]]},  # noqa: E731
                                   "difference": "B charges."}
    monkeypatch.setattr(structured, "complete", _model(rows, unbacked))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["no" if "5 euros" in t else "yes" for t, _ in items])
    [row] = dc.compare(A, B, "A", "B")["rows"]
    assert row["kind"] == "only_a" and row["topic"] == "Parking"
    outside = lambda text, span: {"verdict": "differs", "other": {"text": "Parking costs 5 euros.", "cites": [span[1] + 1]},  # noqa: E731
                                  "difference": "B charges."}
    monkeypatch.setattr(structured, "complete", _model(rows, outside))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    assert [r["kind"] for r in dc.compare(A, B, "A", "B")["rows"]] == ["only_a"]


def test_without_the_second_look_the_older_check_still_runs(monkeypatch):
    rows = [{"topic": "Parking", "kind": "only_a", "a": {"text": PARKING, "cites": [3]}, "b": None, "difference": "Only A."},
            {"topic": "Remote work", "kind": "only_a", "a": {"text": "Two days of remote work.", "cites": [2]}, "b": None, "difference": "Only A."}]
    base = _model(rows)

    def complete(role, messages, **k):
        if "said to be missing from the other" in messages[-1]["content"]:
            raise structured.AllProvidersFailed("busy")
        return base(role, messages, **k)
    monkeypatch.setattr(structured, "complete", complete)
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages: ["yes" if "remote" in t else "no" for t, _ in items])
    assert [r["topic"] for r in dc.compare(A, B, "A", "B")["rows"]] == ["Parking"]


def test_a_difference_that_only_restates_the_same_fact_is_dropped(monkeypatch):
    rows = [{"topic": "Notice", "kind": "differs", "a": {"text": "Call at least 48 hours before.", "cites": [1]},
             "b": {"text": "Phone two days ahead or more.", "cites": [4]}, "difference": "48 hours against two days."},
            {"topic": "Remote work", "kind": "differs", "a": {"text": "Two remote days.", "cites": [2]},
             "b": {"text": "Three remote days.", "cites": [5]}, "difference": "B allows one more day."}]
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    monkeypatch.setattr(structured, "complete", _model(rows, same=lambda a, b: "48 hours" in a))
    out = dc.compare(A, B, "A", "B")
    assert [r["topic"] for r in out["rows"]] == ["Remote work"] and out["stats"]["dropped_same_fact"] == 1
    base = _model(rows, same=lambda a, b: True)

    def busy(role, messages, **k):              # the check can't run: every row is kept
        if "were reported as" in messages[-1]["content"]:
            raise structured.AllProvidersFailed("busy")
        return base(role, messages, **k)
    monkeypatch.setattr(structured, "complete", busy)
    assert len(dc.compare(A, B, "A", "B")["rows"]) == 2


def test_a_passage_is_cut_into_its_sections():
    text = ("Holidays\nYou get 28 paid days each year if you work full time, and bank holidays are extra on top of that, "
            "always.\nNew babies\nMaternity leave lasts 26 weeks and is paid in full, and the other parent gets four weeks.\n"
            + "One more sentence about something else entirely that goes on. " * 12)
    got = dc._pieces(text)
    assert got[0].startswith("Holidays You get 28") and got[1].startswith("New babies Maternity")   # headings join their text
    assert len(got) >= 4 and all(len(p) <= dc.PIECE_MAX_CHARS + 70 for p in got)                  # a long paragraph is cut
    assert dc._pieces("One short line.") == ["One short line."]


def test_a_passage_holding_two_sections_is_compared_with_both_counterparts():
    # A's second passage ends the insurance section and starts the release notes; B keeps them apart
    insurance = "Legal help. We pay solicitors up to 50,000 pounds in a dispute with a neighbour about a boundary or noise."
    release = "Lantern 5 release. Feature work stops on 12 June and the general release is on 14 July for all customers."
    a = _chunks([f"Home insurance. Contents are covered up to 60,000 pounds; items over 2,000 pounds must be named.\n{insurance[:60]}",
                 f"{insurance}\n{release}"])
    b = _chunks(["Your home cover. Contents up to 60,000 pounds in total, for everything in the house. Name anything over "
                 "2,000 pounds.\nNeighbour disputes: we pay lawyers up to 25,000 pounds for a fight with the people next "
                 "door about a fence, a hedge or noise.",
                 "Meet Lantern 5! It ships on 14 July. Feature work stops on 12 June, and customers get it the same day."])
    va, vb = dc._embed([c["chunk"] for c in a]), dc._embed([c["chunk"] for c in b])
    found = {(i, j) for i, j, _ in dc.pairs(a, b, va, vb)[0]}
    assert {(1, 1), (1, 0)} <= found


def test_the_same_point_reported_by_two_parts_is_shown_once():
    def row(a, b, ca, cb):
        return {"kind": "differs", "a": {"text": a, "cites": [{"chunk_id": c} for c in ca]},
                "b": {"text": b, "cites": [{"chunk_id": c} for c in cb]}}
    first = row("Staff get 25 days of holiday a year.", "Staff get 28 paid days a year.", [0], [5])
    again = row("Every full-time member of staff receives 25 days of paid holiday.", "You get 28 paid days each year.", [0, 1], [5])
    other = row("A doctor's note is needed from day 4.", "A medical note is needed from day 8.", [0], [5])
    elsewhere = row("Staff get 25 days of holiday a year.", "Staff get 28 paid days a year.", [3], [5])     # no shared passage
    assert dc._dedupe([first, again, other, elsewhere]) == [first, other, elsewhere]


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
    assert r.status_code == 404                                       # refused before any work starts (2.3 access rule)
    with pytest.raises(jobs.UserFacingError, match="can't be compared"):          # and by the builder itself
        dc.build(mine, {"with": theirs}, lambda *a: None)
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
    monkeypatch.setattr(dc, "pairs", lambda a_all, b_all, va, vb, *a, **k: ([(i, i, 0.9) for i in range(len(a_all))], [], []))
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


def test_a_big_comparison_says_how_much_it_left_out(monkeypatch):
    monkeypatch.setattr(dc, "MAX_PAIRS", 1)                 # two pairs differ (leave, remote): one is compared
    monkeypatch.setattr(dc, "TOGETHER", 0)                  # in parts, as a big file is
    monkeypatch.setattr(dc, "MAX_PASSAGES", 4)              # five passages each: one of each is never read
    monkeypatch.setattr(structured, "complete", _model([]))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    stats = dc.compare(A, B, "A", "B")["stats"]
    assert stats["pairs"] == 1 and stats["pairs_left_out"] >= 1 and stats["passages_left_out"] == 2
    monkeypatch.setattr(dc, "MAX_PAIRS", 30)
    monkeypatch.setattr(dc, "MAX_PASSAGES", 400)
    stats = dc.compare(A, B, "A", "B")["stats"]
    assert stats["pairs_left_out"] == 0 and stats["passages_left_out"] == 0


def test_a_one_sided_claim_is_never_checked_against_its_own_document(monkeypatch):
    # with "only in A" and "only in B" in one call, A's own passage (shown for the B claim) "confirmed" the A claim
    rows = [{"topic": "Parking", "kind": "only_a", "a": {"text": PARKING, "cites": [3]}, "b": None, "difference": "Only A."},
            {"topic": "Gym", "kind": "only_b", "a": None, "b": {"text": GYM, "cites": [6]}, "difference": "Only B."}]
    base, calls, checked = _model(rows, lambda text, span: {"verdict": "same"}), [], []

    def complete(role, messages, **k):
        prompt = messages[-1]["content"]
        if "said to be missing from the other" in prompt:
            calls.append(prompt)
        return base(role, messages, **k)

    def strict(items, passages):
        checked.append(([t for t, _ in items], " ".join(p["chunk"] for p in passages)))
        return ["no"] * len(items)
    monkeypatch.setattr(structured, "complete", complete)
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    monkeypatch.setattr(structured, "llm_verify_statements", strict)
    assert sorted(r["topic"] for r in dc.compare(A, B, "A", "B")["rows"]) == ["Gym", "Parking"]
    assert len(calls) == 2                                                          # one call per direction
    for prompt in calls:
        passages = "".join(re.findall(r"<<<PASSAGE \[\d+\][^\n]*\n(.*)", prompt))
        claim = CLAIM_LINE.search(prompt).group(2)
        assert claim not in passages                                                # never its own document's text
    for claims, passages in checked:
        assert not any(c in passages for c in claims)


def test_model_calls_stay_within_the_text_budget():
    # 14 Dec: eight pairs of 1,000-character passages passed the free tier's request size, and parts came back empty
    long_a = _chunks([f"Section {i}. " + "word " * 300 for i in range(12)])          # about 1,500 characters each
    long_b = _chunks([f"Part {i}. " + "term " * 300 for i in range(12)])
    found = [(i, i, 0.9) for i in range(12)]
    calls = dc._pack(found, long_a, long_b)
    assert [p for c in calls for p in c] == found                                    # every pair, once, in order
    for c in calls:
        size = sum(len(long_a[i]["chunk"]) for i in {i for i, _, _ in c}) + sum(len(long_b[j]["chunk"]) for j in {j for _, j, _ in c})
        assert size <= dc.BATCH_CHARS or len(c) == 1
    mid_a = _chunks([f"Section {i}. " + "word " * (dc.BATCH_CHARS // 25) for i in range(6)])   # a fifth of a call each
    mid_b = _chunks([f"Part {i}. " + "term " * (dc.BATCH_CHARS // 25) for i in range(6)])
    shared = [(0, j, 0.9) for j in range(6)]                                         # one A passage against six B passages
    assert len(dc._pack(shared, mid_a, mid_b)) == 2                                  # A's passage is counted once per call
    short = [(i, i, 0.9) for i in range(10)]
    assert [len(c) for c in dc._pack(short, A * 2, B * 2)] == [8, 2]                 # short passages: BATCH pairs a call


def test_a_change_of_duty_word_is_never_called_the_same_fact(monkeypatch):
    # 14 Dec: "will be used" against "may be used" was judged the same fact by the model, and the change was lost
    def row(topic, a, b):
        return {"topic": topic, "kind": "differs", "difference": "d",
                "a": {"text": a, "cites": [{"doc": "a", "chunk_id": 0, "page": 1}]}, "b": {"text": b, "cites": [{"doc": "b", "chunk_id": 0, "page": 1}]}}
    rows = [row("Use", "Ideally, the CSF will be used alongside other risks.", "Ideally, the CSF may be used alongside other risks."),
            row("Duty", "Staff must register their bikes.", "Staff should register their bikes."),
            row("Late loads", "Deliveries over two hours late may be refused.", "A load over two hours late can be sent back."),
            row("Notice", "Call at least 48 hours before.", "Phone two days ahead or more.")]
    asked = []

    def complete(role, messages, **k):
        asked.extend(re.findall(r"<<<PASSAGE \[\d+\][^\n]*\n(.*)", messages[-1]["content"]))
        n = len(re.findall(r"<<<PASSAGE", messages[-1]["content"])) // 2
        return json.dumps({"items": [{"id": i + 1, "same": True} for i in range(n)]}), type("C", (), {"provider": "t", "model": "m"})()
    monkeypatch.setattr(structured, "complete", complete)
    gone = dc._same_fact(rows)
    assert {r["topic"] for r in rows if id(r) in gone} == {"Late loads", "Notice"}      # the model's "same" stands only there
    assert not any("will be used" in t or "must register" in t for t in asked)         # the duty changes aren't even asked


def test_a_paraphrased_quote_shows_the_documents_own_sentence(monkeypatch):
    rows = [{"topic": "Annual leave", "kind": "differs", "difference": "B gives five more days.",
             "a": {"text": "Employees get 20 days paid annual leave every calendar year.", "cites": [1]},
             "b": {"text": "Employees get 25 days paid annual leave every calendar year.", "cites": [4]}},
            {"topic": "Remote work", "kind": "differs", "difference": "B allows one more day.",
             "a": {"text": "Canteen opens at noon.", "cites": [2]},          # nothing in its passage says this
             "b": {"text": "Staff may work remotely three days a week.", "cites": [5]}}]
    monkeypatch.setattr(structured, "complete", _model(rows))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    topics = {r["topic"]: r for r in dc.compare(A, B, "A", "B")["rows"]}
    leave = topics["Annual leave"]
    assert leave["a"]["text"] == LEAVE and leave["a"]["quoted"] is True
    assert leave["b"]["text"] == LEAVE.replace("20 days", "25 days") and leave["b"]["quoted"] is True
    remote = topics["Remote work"]
    assert remote["a"]["text"] == "Canteen opens at noon." and remote["a"]["quoted"] is False     # kept, and said so
    assert remote["b"]["text"] == REMOTE.replace("two days", "three days") and remote["b"]["quoted"] is True


def test_a_quote_from_one_item_of_a_long_list_shows_that_item():
    chunk = {"chunk": "They include: • Guides that explain each step of the plan in detail • Quick-Start Guides that give "
                      "actionable guidance on moving from older versions to version 2.0 • A glossary", "page": 1, "chunk_id": 0}
    got = dc._verbatim("Quick-Start Guides give guidance on moving from older versions to version 2.0.", [chunk])
    assert got == "Quick-Start Guides that give actionable guidance on moving from older versions to version 2.0"
    assert dc._verbatim("Quick-Start Guides that give actionable guidance", [chunk]) == "Quick-Start Guides that give actionable guidance"


def test_the_second_looks_other_side_shows_the_documents_own_sentence(monkeypatch):
    rows = [{"topic": "Remote work", "kind": "only_a", "a": {"text": REMOTE, "cites": [2]}, "b": None,
             "difference": "Only A allows remote work."}]
    def recheck(text, span):
        return {"verdict": "differs", "other": {"text": "Staff may work remotely three days each week.", "cites": [span[0]]},
                "difference": "B allows one more day."}
    monkeypatch.setattr(structured, "complete", _model(rows, recheck))
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    [row] = dc.compare(A, B, "A", "B")["rows"]
    assert row["kind"] == "differs" and row["b"]["text"] == REMOTE.replace("two days", "three days") and row["b"]["quoted"]


def test_a_busy_minute_doesnt_let_invented_rows_through(monkeypatch):
    # the second look and the same-fact check get one more try; rows still unchecked after that are counted
    rows = [{"topic": "Remote work", "kind": "only_a", "a": {"text": REMOTE, "cites": [2]}, "b": None,
             "difference": "Only A allows remote work."},
            {"topic": "Annual leave", "kind": "differs", "difference": "Same thing.",
             "a": {"text": LEAVE, "cites": [1]}, "b": {"text": LEAVE.replace("20 days", "25 days"), "cites": [4]}}]
    calls = {"recheck": 0, "same": 0}

    def recheck(text, span):
        calls["recheck"] += 1
        return {"verdict": "same", "same_cites": [span[0]]}

    def same(x, y):
        calls["same"] += 1
        return True
    real = _model(rows, recheck, same)
    busy = {"recheck": 1, "same": 1}                     # each check's first call fails

    def complete(role, messages, **k):
        prompt = messages[-1]["content"]
        kind = "recheck" if "said to be missing from the other" in prompt else "same" if "were reported as" in prompt else None
        if kind and busy[kind]:
            busy[kind] -= 1
            from services.llm_router import AllProvidersFailed
            raise AllProvidersFailed("busy")
        return real(role, messages, **k)
    monkeypatch.setattr(structured, "complete", complete)
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages: ["yes"] * len(items))
    out = dc.compare(A, B, "A", "B")
    assert out["rows"] == [] and out["stats"]["rows_unchecked"] == 0       # both checks answered on their second try
    assert calls["recheck"] >= 1 and calls["same"] >= 1


def test_rows_no_model_could_double_check_are_shown_and_counted(monkeypatch):
    rows = [{"topic": "Annual leave", "kind": "differs", "difference": "B gives five more days.",
             "a": {"text": LEAVE, "cites": [1]}, "b": {"text": LEAVE.replace("20 days", "25 days"), "cites": [4]}}]
    real = _model(rows)

    def complete(role, messages, **k):
        if "were reported as" in messages[-1]["content"]:
            from services.llm_router import AllProvidersFailed
            raise AllProvidersFailed("busy all day")
        return real(role, messages, **k)
    monkeypatch.setattr(structured, "complete", complete)
    monkeypatch.setattr(structured, "verify_statements", lambda items, passages: ["yes"] * len(items))
    out = dc.compare(A, B, "A", "B")
    assert [r["topic"] for r in out["rows"]] == ["Annual leave"] and out["stats"]["rows_unchecked"] == 1


def test_a_replacement_quote_keeps_the_fact_that_differs():
    # 15 Dec: "recordings arrive within a month" was replaced by "Will talks be recorded?", losing the month
    chunk = {"chunk": "Will talks be recorded? Yes, and everyone who attended gets them within a month.\n\n"
                      "Lunch and coffee are included each day.", "page": 1, "chunk_id": 0}
    other = "Talks are recorded and sent to attendees within two weeks."
    got = dc._verbatim("Talks are recorded, within a month.", [chunk], other)        # closest alone: the question
    assert got is not None and "within a month" in got
    assert dc._verbatim("Attendees receive talks within one month.", [chunk], other) is None   # nothing keeps "one month": not quoted
    assert dc._facts("two weeks, 2 weeks, a fortnight, 30 days") == {"2", "week", "fortnight", "30", "day"}
