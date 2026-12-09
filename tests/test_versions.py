"""2.1 version compare: the diff (services/version_diff.py), chains and the changes artifact (services/versions.py,
routers/versions.py)."""

import json
import uuid

from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import jobs
from services import version_diff as vd
from services.demo import DEMO_CLIENT

init_db()
client = TestClient(app)

OLD = {
    1: """MASTER SERVICES AGREEMENT
Acme Ltd confidential

1. Fees
The Client shall pay the Supplier a monthly fee of $4,000. Invoices are due within 30 days of receipt.
Late payments accrue interest at 2% per month.

2. Term
This Agreement starts on 1 March 2026 and runs for twelve months.
""",
    2: """Acme Ltd confidential

3. Support
The Supplier must answer all support requests within one business day.
The Supplier provides support by email and phone.
Support is available on weekdays from 9am to 6pm.
""",
    3: """Acme Ltd confidential

4. Termination
Either party may end this Agreement with 60 days' written notice.
The Supplier keeps ownership of its tools and templates.
""",
}

NEW = {
    1: """MASTER SERVICES AGREEMENT
Acme Ltd confidential

1. Fees
The Client shall pay the Supplier a monthly fee of $4,500. Invoices are due within 30 days of receipt.
Late payments accrue interest at 2% per month!

2. Term
This Agreement starts on 1 April 2026 and runs for twelve months.
""",
    2: """Acme Ltd confidential

3. Support
The Supplier may answer support requests within one business day.
The Supplier offers support by email and phone.
Support is available on weekdays from 9am to 6pm.
The Supplier keeps ownership of its tools and templates.
""",
    3: """Acme Ltd confidential

4. Termination
Either party may end this Agreement with 60 days' written notice.
Fees already paid are not refunded.
""",
}


def _by_text(changes, needle):
    return next(c for c in changes if needle in ((c.new.text if c.new else "") + (c.old.text if c.old else "")))


def test_units_skip_running_headers_and_keep_sections():
    us = vd.units(OLD)
    assert not any("confidential" in u.norm for u in us)
    fee = next(u for u in us if "$4,000" in u.text)
    assert fee.page == 1 and fee.section == "1. Fees"
    assert next(u for u in us if "weekdays" in u.text).section == "3. Support"


def test_only_heading_like_lines_start_a_section():
    for line in ("1. Fees", "Section 4.2 Payment", "MASTER SERVICES AGREEMENT", "Termination Rights", "iv. Notices"):
        assert vd._is_heading(line), line
    for line in ("Late payments accrue interest at 2% per month!", "the supplier answers quickly", "Is this binding?",
                 "The Client shall pay the fee.", "Either party may end this Agreement with 60 days' written notice"):
        assert not vd._is_heading(line), line


def test_each_kind_of_edit_is_found_and_categorised():
    changes = vd.diff(OLD, NEW)
    fee = _by_text(changes, "monthly fee")
    assert fee.type == "changed" and fee.category == "numbers" and fee.material is True
    assert "4000" in vd.describe(fee) and "4500" in vd.describe(fee)
    start = _by_text(changes, "starts on")
    assert start.category == "dates" and start.material is True
    support = _by_text(changes, "answer")
    assert support.category == "obligations" and support.material is True        # must -> may, and "all" dropped
    late = _by_text(changes, "Late payments")
    assert late.category == "format" and late.material is False                   # "." -> "!" only
    offers = _by_text(changes, "by email and phone")
    assert offers.category == "wording" and offers.material is None                # the model decides
    moved = _by_text(changes, "ownership of its tools")
    assert moved.type == "moved" and moved.old.page == 3 and moved.new.page == 2 and moved.material is False
    refund = _by_text(changes, "not refunded")
    assert refund.type == "added" and refund.category == "obligations"
    assert not any("weekdays" in (c.new.text if c.new else "") for c in changes)  # unchanged text isn't reported
    assert len(changes) == 7


def test_long_sentences_are_cut_around_the_edit():
    head = "word " * 200
    old, new = vd.window(head + "the risk will increase sharply over time.", head + "the risk will decrease sharply over time.", 120)
    assert "increase" in old and "decrease" in new and old.startswith("…") and len(old) < 200
    assert vd.window("short", "short text", 120) == ("short", "short text")
    added, none = vd.window("x " * 200, None, 50)
    assert none is None and added.endswith("…") and len(added) <= 52


def test_identical_versions_have_no_changes():
    assert vd.diff(OLD, OLD) == []


def test_word_diff_marks_only_what_changed():
    d = vd.word_diff("a monthly fee of $4,000.", "a monthly fee of $4,500.")
    assert d == [["eq", "a monthly fee of "], ["del", "$4,000"], ["ins", "$4,500"], ["eq", "."]] and any(op == "del" for op, _ in d) and any(op == "ins" for op, _ in d)
    assert "".join(t for op, t in d if op != "ins") == "a monthly fee of $4,000."


# ── Chains (API) ──

def _h(owner):
    return {"X-Client-Id": owner}


def _doc(owner, name="contract.txt", status="indexed"):
    with SessionLocal() as db:
        d = Document(id=str(uuid.uuid4()), filename=name, file_type="txt", file_size=10, status=status, client_id=owner)
        db.add(d)
        db.commit()
        return d.id


def _link(owner, doc_id, previous_id):
    return client.put(f"/api/documents/{doc_id}/previous", json={"previous_id": previous_id}, headers=_h(owner))


def test_a_chain_is_linked_listed_and_kept_linear():
    me = str(uuid.uuid4())
    v1, v2, v3, other = _doc(me, "v1.txt"), _doc(me, "v2.txt"), _doc(me, "v3.txt"), _doc(me, "other.txt")
    assert _link(me, v2, v1).status_code == 200
    r = _link(me, v3, v2)
    assert [v["filename"] for v in r.json()["versions"]] == ["v1.txt", "v2.txt", "v3.txt"]
    assert [v["id"] for v in client.get(f"/api/documents/{v1}/versions", headers=_h(me)).json()["versions"]] == [v1, v2, v3]
    assert _link(me, v1, v3).status_code == 400                     # no loops
    assert _link(me, v1, v1).status_code == 400
    r = _link(me, other, v1)
    assert r.status_code == 409 and "v2.txt" in r.json()["detail"]  # v1 already has a newer version
    listed = {d["id"]: d for d in client.get("/api/documents/", headers=_h(me)).json()}
    assert listed[v2]["previous_id"] == v1
    assert _link(me, v3, None).status_code == 200                   # unlink
    assert [v["id"] for v in client.get(f"/api/documents/{v1}/versions", headers=_h(me)).json()["versions"]] == [v1, v2]


def test_only_your_own_indexed_documents_can_be_linked():
    me, them = str(uuid.uuid4()), str(uuid.uuid4())
    mine, theirs, busy = _doc(me), _doc(them), _doc(me, status="processing")
    assert _link(me, mine, theirs).status_code == 404
    assert _link(them, mine, None).status_code == 404
    assert client.get(f"/api/documents/{mine}/versions", headers=_h(them)).status_code == 404
    assert _link(me, mine, busy).status_code == 409
    with SessionLocal() as db:
        sample = db.query(Document).filter(Document.client_id == DEMO_CLIENT).first()
    if sample:
        assert _link(me, mine, sample.id).status_code == 404       # the shared samples can't join a chain


def test_deleting_a_middle_version_joins_the_chain():
    me = str(uuid.uuid4())
    v1, v2, v3 = _doc(me, "v1.txt"), _doc(me, "v2.txt"), _doc(me, "v3.txt")
    _link(me, v2, v1)
    _link(me, v3, v2)
    assert client.delete(f"/api/documents/{v2}", headers=_h(me)).status_code == 200
    assert [v["id"] for v in client.get(f"/api/documents/{v3}/versions", headers=_h(me)).json()["versions"]] == [v1, v3]


# ── The changes artifact ──

def test_changes_are_built_reviewed_and_limited_to_one_chain(monkeypatch):
    import services.llm_router as router
    from services import sources

    monkeypatch.setattr(jobs, "submit", lambda artifact_id, build: jobs.run(artifact_id, build))
    me = str(uuid.uuid4())
    v1, v2, stranger = _doc(me, "msa-v1.txt"), _doc(me, "msa-v2.txt"), _doc(me, "unrelated.txt")
    _link(me, v2, v1)
    monkeypatch.setattr(sources, "pages", lambda doc_id: OLD if doc_id in (v1, stranger) else NEW)

    asked = []

    def model(role, messages, **k):
        prompt = messages[0]["content"]
        asked.append(prompt)
        n = prompt.count("\n   OLD:")
        # the model tries to call everything immaterial: only wording / added verdicts may follow it
        return json.dumps({"results": [{"id": i, "material": False, "explanation": f"explained {i}"} for i in range(1, n + 1)]}), None
    monkeypatch.setattr(router, "complete", model)

    r = client.post(f"/api/documents/{v2}/artifacts/changes", json={"against": v1}, headers=_h(me))
    assert r.status_code == 200, r.text
    p = r.json()["payload"]
    assert p["old"]["filename"] == "msa-v1.txt" and p["new"]["filename"] == "msa-v2.txt"
    assert p["stats"]["total"] == 7 and p["stats"]["moved"] == 1 and p["stats"]["added"] == 1
    by = {c["category"]: c for c in p["changes"]}
    assert by["numbers"]["material"] is True and by["numbers"]["explanation"].startswith("explained")
    assert by["dates"]["material"] is True and by["obligations"]["material"] is True
    assert by["wording"]["material"] is False                         # the model's call
    assert by["format"]["material"] is False and by["format"]["explanation"] == "Punctuation, case or spacing only."
    assert by["numbers"]["diff"] and by["numbers"]["old"]["page"] == 1 and by["numbers"]["new"]["section"] == "1. Fees"
    assert len(asked) == 1 and "Late payments" not in asked[0]         # format-only changes never reach the model
    assert "<<<" in asked[0]                                          # document text is fenced

    r = client.post(f"/api/documents/{v2}/artifacts/changes", json={"against": stranger}, headers=_h(me))
    assert r.json()["status"] == "failed" and "same document" in r.json()["error"]
    assert client.post(f"/api/documents/{v2}/artifacts/changes", json={}, headers=_h(me)).status_code == 400


def test_without_a_model_the_plain_explanations_stay(monkeypatch):
    import services.llm_router as router

    def down(*a, **k):
        raise router.AllProvidersFailed("all down")
    monkeypatch.setattr(router, "complete", down)
    changes = vd.diff(OLD, NEW)
    for c in changes:
        c.explanation = vd.describe(c)
    from services import versions

    assert versions.review(changes) == (0, [])
    wording = next(c for c in changes if c.category == "wording")
    assert wording.material is None and wording.explanation == "Reworded."
