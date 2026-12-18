"""S1: the brief builder (short and long documents), its checks, and the automatic start after indexing."""

import json

import pytest

from services import brief, structured
from services.llm_router import Candidate


@pytest.fixture()
def index(tmp_path):
    def make(chunks, pages=None):
        (tmp_path / "doc_meta.json").write_text(json.dumps({"chunks": chunks, "pages": pages or [1] * len(chunks)}))
        return tmp_path
    return make


def _no_retrieval(monkeypatch, good=("What was revenue",)):
    import services.retrieval as retrieval
    monkeypatch.setattr(retrieval, "retrieve_hybrid",
                        lambda doc, q, top_k=1, rerank_query=None: [{"rerank_score": 0.9 if q in good else 0.0}])


def test_short_document_one_call_with_all_checks(monkeypatch, index):
    d = index(["Northwind revenue was 48.2 million dollars, up 18 percent.", "Leadership flagged three risks."])
    reply = {"title": "Northwind Q3", "summary": [{"text": "Revenue was 48.2 million dollars.", "cites": [1]}],
             "key_numbers": [{"label": "Revenue", "value": "48.2 million dollars", "cites": [1]},
                             {"label": "Growth", "value": "19 percent", "cites": [1]},           # not verbatim: dropped
                             {"label": "Report version", "value": "18", "cites": [1]}],          # bookkeeping: dropped
             "outline": [{"title": "Risks", "cites": [2]}],
             "glossary": [], "questions": ["What was revenue", "Who is the CEO?"]}
    calls = []

    def fake(role, messages, **kw):
        calls.append(role)
        if role == "verify":
            n = messages[-1]["content"].count("(cites:")
            return json.dumps({"results": [{"id": i + 1, "supported": "yes",
                                            "evidence": "Northwind revenue was 48.2 million dollars, up 18 percent"}
                                           for i in range(n)]}), Candidate("groq", "m")
        return json.dumps(reply), Candidate("groq", "m")

    monkeypatch.setattr(structured, "complete", fake)
    _no_retrieval(monkeypatch)
    out = brief.build("doc", "q3.txt", None, lambda *a, **k: None, index_dir=d).payload
    assert calls == ["answer", "verify"]
    assert [k["value"] for k in out["key_numbers"]] == ["48.2 million dollars"]
    assert out["key_numbers"][0]["cites"] == [{"chunk_id": 0, "page": 1}]
    assert out["questions"] == ["What was revenue?"]                    # unanswerable one filtered, "?" added
    assert out["outline"] == [{"title": "Risks", "level": 1, "page": 1, "source": "derived"}]
    assert out["stats"]["numbers_dropped"] == 2 and out["stats"]["map_reduce"] is False


def test_long_document_reads_every_section_and_tops_up_the_glossary(monkeypatch, index):
    chunks = [f"Section {i}. Term{i} means thing number {i}." for i in range(45)]
    d = index(chunks, [i // 3 + 1 for i in range(45)])
    roles = []

    def fake(role, messages, **kw):
        roles.append(role)
        user = messages[-1]["content"]
        if role == "rewrite":                       # map step: one note + one term per section
            first = int(user.split("Section ")[1].split(".")[0])
            return json.dumps({"points": [{"text": f"Part from {first}", "cites": [1]}], "key_numbers": [],
                               "glossary": [{"term": f"Term{first}", "definition": f"thing number {first}", "cites": [1]}],
                               "headings": []}), Candidate("groq", "small")
        if role == "verify":
            n = user.count("(cites:")
            return json.dumps({"results": [{"id": i + 1, "supported": "yes", "evidence": "means thing number"} for i in range(n)]}), Candidate("groq", "m")
        return json.dumps({"title": "T", "summary": [{"text": "A summary.", "cites": [1]}], "key_numbers": [],
                           "outline": [], "glossary": [], "questions": []}), Candidate("groq", "big")

    monkeypatch.setattr(structured, "complete", fake)
    _no_retrieval(monkeypatch)
    out = brief.build("doc", "long.pdf", None, lambda *a, **k: None, index_dir=d).payload
    assert roles.count("rewrite") == 3                                       # 45 chunks / 20 per section
    assert out["stats"]["map_reduce"] and out["stats"]["added_from_sections"] == 3
    assert [g["term"] for g in out["glossary"]] == ["Term0", "Term20", "Term40"]
    assert out["glossary"][1]["cites"] == [{"chunk_id": 20, "page": 7}]     # cites point at the real passage


def test_pdf_bookmarks_become_the_outline(tmp_path):
    import fitz

    pdf = fitz.open()
    for _ in range(3):
        pdf.new_page()
    pdf.set_toc([[1, "Introduction", 1], [2, "Scope", 2], [3, "Too deep", 2], [1, "Risks", 3]])
    path = tmp_path / "x.pdf"
    pdf.save(path)
    assert brief.pdf_outline(str(path)) == [{"title": "Introduction", "level": 1, "page": 1},
                                            {"title": "Scope", "level": 2, "page": 2},
                                            {"title": "Risks", "level": 1, "page": 3}]
    assert brief.pdf_outline(None) == [] and brief.pdf_outline(str(tmp_path / "missing.pdf")) == []


def test_indexing_queues_the_brief(monkeypatch):
    import uuid

    from models.database import Document, SessionLocal, init_db
    from routers import documents
    from services import artifacts

    init_db()
    asked = []
    monkeypatch.setattr(artifacts, "request", lambda db, doc, kind, params, client_id=None: asked.append((doc.id, kind)))
    monkeypatch.setattr(documents, "run_ingestion", lambda *a, **k: {"page_count": 1, "chunk_count": 1, "index_path": "x", "summary": "s"})
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="a.txt", file_type="txt", status="processing", client_id="c")
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    documents.process_document(doc_id, "unused", "txt")
    assert asked == [(doc_id, "brief"), (doc_id, "privacy")]      # the personal-data scan follows the brief


@pytest.mark.parametrize("label,value,keep", [
    ("Q3 revenue", "48.2 million dollars", True), ("open roles", "11", True), ("customers added", "over 200", True),
    ("review deadline year", "2028", True), ("Publication date", "February 26, 2024", True), ("Quarter", "Q4 2026", True),
    ("Conversion rate", "4 percent", True),
    ("Framework version number", "2.0", False), ("Report revision", "3", False), ("MAP category", "MAP 1", False),
    ("Reference", "Table 4", False), ("CSF Tier number for Partial", "1", False), ("generation example", "1.0", False), ("Table listing MAP categories", "2", False), ("Section number for effectiveness", "4.", False),
    ("Core functions", "4.", True),
])
def test_bookkeeping_numbers_are_not_key_figures(label, value, keep):
    assert brief._filler(brief.KeyNumber(label=label, value=value)) is (not keep)
