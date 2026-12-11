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
