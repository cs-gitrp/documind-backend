"""The Python SDK (sdk/python) against the real API in-process: upload, ask, a table across documents, research,
a redacted copy, and parsing of the chat stream's markers."""

import sys
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import init_db

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sdk" / "python"))
from documind_sdk import DocuMind, DocuMindError, parse_stream  # noqa: E402

init_db()


def test_the_stream_is_parsed_into_text_markers_and_sources():
    body = ('\n⟦route {"route": "rag"}⟧\nThe rent is 900 [1].\n⟦visual {"kind": "flow", "n": 1}⟧\n⟦visual {"kind": "flow", "n": 2}⟧\n'
            '__SESSION_ID__s-1__SOURCES__[{"page": 2, "text": "Rent: 900"}]')
    a = parse_stream(body)
    assert a.text == "The rent is 900 [1]." and a.session_id == "s-1" and a.sources[0]["page"] == 2
    assert a.route == {"route": "rag"} and a.visual["n"] == 2                       # the last snapshot wins


def test_the_sdk_uploads_asks_extracts_and_redacts(tmp_path, monkeypatch):
    http = TestClient(app)
    dm = DocuMind(api_key="sdk-test-client", base_url="http://testserver", http=http)
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Invoice from Acme. Contact billing@acme.example. Amount due: 1,200 dollars.")
    path = tmp_path / "invoice.pdf"
    pdf.save(str(path))
    doc = dm.upload(path, poll_s=0.1)
    assert doc["status"] == "indexed" and any(d["id"] == doc["id"] for d in dm.documents())

    monkeypatch.setattr("routers.chat.stream_response", lambda messages, temperature: iter(["Acme bills 1,200 dollars [1]."]))
    monkeypatch.setattr("services.web_lookup.gap", lambda *a, **k: None)
    a = dm.ask("How much does Acme bill?", document_id=doc["id"], mode="rag")
    assert "1,200" in a.text and a.sources and a.session_id

    def run_extraction(docs, request):
        yield {"fields": ["Vendor"], "done": 1, "total": 1, "pending": [],
               "rows": [{"doc_id": doc["id"], "filename": "invoice.pdf", "cells": {"Vendor": {"value": "Acme", "cites": [], "support": "yes"}}}]}

    monkeypatch.setattr("services.extraction.run", run_extraction)
    t = dm.extract_table("extract the vendor from each invoice")
    assert t.fields == ["Vendor"] and t.csv.splitlines() == ["Document,Vendor", "invoice.pdf,Acme"]

    out = dm.redacted(doc["id"], tmp_path / "invoice (redacted).pdf")
    assert "billing@acme.example" not in fitz.open(str(out))[0].get_text()
    with pytest.raises(DocuMindError) as e:
        DocuMind(api_key="someone-else", base_url="http://testserver", http=http).redacted(doc["id"], tmp_path / "x.pdf")
    assert e.value.status == 404
