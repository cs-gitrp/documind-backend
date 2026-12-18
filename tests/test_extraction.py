"""A table across documents: columns from the question, one cited row per document, streamed; unstated stays empty."""

import json
import uuid

from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import extraction, structured

init_db()
client = TestClient(app)

TEXT = {
    "acme.pdf": "Invoice from Acme Corp. Amount due: $1,200. Due date: 15 January 2027.",
    "globex.pdf": "Globex invoice. Total: $980. Payment terms: net 30.",
}


def _library(monkeypatch):
    owner = "extract-" + uuid.uuid4().hex[:8]
    db = SessionLocal()
    ids = {}
    for name in TEXT:
        d = Document(id=str(uuid.uuid4()), filename=name, file_type="pdf", status="indexed", client_id=owner)
        db.add(d)
        ids[d.id] = name
    db.commit()
    db.close()
    monkeypatch.setattr("services.retrieval.retrieve_hybrid",
                        lambda doc_id, q, top_k=6, **k: [{"chunk": TEXT[ids[doc_id]], "page": 1, "chunk_id": 0}])

    def gen(schema, task, passages, **k):
        text = passages[0]["chunk"]
        cells = [extraction.Cell(field="Vendor", value=text.split()[0] if "Acme" not in text else "Acme Corp", cites=[1])]
        cells.append(extraction.Cell(field="Amount", value="$1,200" if "Acme" in text else "$980", cites=[1]))
        if "Due date" in text:
            cells.append(extraction.Cell(field="Due date", value="15 January 2027", cites=[1]))
        else:
            cells.append(extraction.Cell(field="Due date", value="", cites=[]))         # not stated: no guess
        return structured.Result(data=extraction.Row(cells=cells), verified=True)

    monkeypatch.setattr(structured, "generate", gen)
    return owner


def test_fields_come_from_the_question():
    assert extraction.fields_from_question("extract the vendor, amount and due date from these invoices") == ["Vendor", "Amount", "Due date"]
    assert extraction.wants_extraction("Pull out the rent and start date for each lease")
    assert not extraction.wants_extraction("what is the rent?")


def test_a_table_across_documents_streams_cited_rows_and_leaves_unstated_cells_empty(monkeypatch):
    owner = _library(monkeypatch)
    body = client.post("/api/chat/", json={"query": "extract the vendor, amount and due date from these invoices", "mode": "auto"},
                       headers={"X-Client-Id": owner}).text
    snaps = [json.loads(s.split("⟧", 1)[0]) for s in body.split("⟦visual ")[1:]]
    assert snaps[0]["done"] == 0 and snaps[-1]["done"] == 2 == snaps[-1]["total"]       # filled in live
    rows = {r["filename"]: r for r in snaps[-1]["rows"]}
    assert rows["acme.pdf"]["cells"]["Due date"]["value"] == "15 January 2027"
    assert rows["acme.pdf"]["cells"]["Amount"]["cites"][0]["text"].startswith("Invoice from Acme")
    assert rows["globex.pdf"]["cells"]["Due date"] is None                              # the document doesn't say
    assert "| globex.pdf | Globex | $980 | not stated |" in body
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]
    saved = client.get(f"/api/chat/sessions/{sid}", headers={"X-Client-Id": owner}).json()[-1]
    assert saved["visual"]["kind"] == "extraction" and len(saved["visual"]["rows"]) == 2
