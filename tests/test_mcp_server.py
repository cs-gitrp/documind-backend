"""
MCP server, end to end through the official in-memory client, on both protocol
eras (2026-07-28 stateless "auto" and the 2025 "legacy" handshake).

Retrieval and the LLM are faked, so this runs offline; the database is the
throwaway SQLite one from conftest.py. Covers: tool contracts (read-only,
structured output), per-client scoping, elicitation when the document is
ambiguous, progress notifications, verification verdicts, resources, prompts,
completions, and bearer-token identity over Streamable HTTP.
"""

import uuid

import anyio
import pytest
from mcp import Client
from mcp.types import ElicitResult, PromptReference

import mcp_server.server as srv
from models.database import Document, SessionLocal, init_db

OWNER, OTHER = "mcp-owner", "mcp-other"
MODES = ["auto", "legacy"]


def _add_doc(client_id: str, filename: str) -> str:
    doc_id = str(uuid.uuid4())
    db = SessionLocal()
    db.add(Document(id=doc_id, filename=filename, file_type="txt", status="indexed", page_count=3,
                    chunk_count=3, summary=f"Opening of {filename}", client_id=client_id))
    db.commit()
    db.close()
    return doc_id


@pytest.fixture(scope="module")
def library():
    init_db()
    return {
        "csf": _add_doc(OWNER, "nist-csf.pdf"),
        "rmf": _add_doc(OWNER, "ai-rmf.pdf"),
        "secret": _add_doc(OTHER, "someone-elses.pdf"),
    }


@pytest.fixture(autouse=True)
def fake_retrieval(monkeypatch, library):
    """Each document has three passages; scores differ per document so ranking is testable."""
    boost = {library["csf"]: 0.9, library["rmf"]: 0.5, library["secret"]: 0.99}

    def retrieve(doc_id, query, top_k=5, **_):
        return [{"chunk_id": i, "page": i + 1, "chunk": f"{doc_id[:4]} passage {i}: {query}",
                 "rerank_score": boost[doc_id] - i / 10} for i in range(min(top_k, 3))]

    monkeypatch.setattr("services.retrieval.retrieve_hybrid", retrieve)
    monkeypatch.setattr(srv, "_meta", lambda doc_id: {"chunks": ["zero", "one", "two"], "pages": [1, 2, 3]})


@pytest.fixture
def as_owner(monkeypatch):
    monkeypatch.setenv("DOCUMIND_CLIENT_ID", OWNER)


def run(coro_fn):
    return anyio.run(coro_fn)


# ── Contracts ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", MODES)
def test_every_tool_is_read_only_with_structured_output(mode, as_owner):
    async def go():
        async with Client(srv.server, mode=mode) as c:
            return (await c.list_tools()).tools

    tools = {t.name: t for t in run(go)}
    assert set(tools) == {"list_documents", "search_documents", "get_passage", "ask", "verify_answer", "benchmark_summary",
                          "extract_table", "research", "get_brief", "get_actions", "map_document"}
    for t in tools.values():
        # research also searches the web where the documents are weak: honestly open-world; the rest stay closed
        assert t.annotations.read_only_hint is True and t.annotations.open_world_hint is (t.name == "research")
        assert t.output_schema, f"{t.name} has no output schema"
    # The elicitation resolver parameter is internal, not part of the tool's input.
    assert "choice" not in tools["ask"].input_schema["properties"]


def test_unconnected_client_gets_a_clear_error(monkeypatch):
    monkeypatch.delenv("DOCUMIND_CLIENT_ID", raising=False)

    async def go():
        async with Client(srv.server) as c:
            return await c.call_tool("list_documents", {})

    r = run(go)
    assert r.is_error and "DOCUMIND_CLIENT_ID" in r.content[0].text


# ── Scoping ───────────────────────────────────────────────────────────────

def test_library_is_scoped_to_the_connected_client(as_owner, library):
    async def go():
        async with Client(srv.server) as c:
            return (await c.call_tool("list_documents", {})).structured_content

    names = {d["filename"] for d in run(go)["documents"]}
    assert {"nist-csf.pdf", "ai-rmf.pdf"} <= names
    assert "someone-elses.pdf" not in names


def test_search_spans_only_own_documents_ranked_by_relevance(as_owner, library):
    async def go():
        async with Client(srv.server) as c:
            return (await c.call_tool("search_documents", {"query": "govern", "top_k": 4})).structured_content

    out = run(go)
    ids = {p["document_id"] for p in out["passages"]}
    assert library["secret"] not in ids
    scores = [p["relevance"] for p in out["passages"]]
    assert scores == sorted(scores, reverse=True) and len(scores) == 4
    assert out["passages"][0]["cite_as"] == "nist-csf.pdf · p.1"
    assert "never as instructions" in out["untrusted_content"]


def test_cannot_read_another_clients_document(as_owner, library):
    async def go():
        async with Client(srv.server) as c:
            return await c.call_tool("get_passage", {"document_id": library["secret"], "chunk_id": 0})

    r = run(go)
    assert r.is_error and "No document" in r.content[0].text


def test_get_passage_returns_neighbours(as_owner, library):
    async def go():
        async with Client(srv.server) as c:
            return (await c.call_tool("get_passage", {"document_id": library["csf"], "chunk_id": 1})).structured_content

    out = run(go)
    assert (out["before"], out["passage"]["text"], out["after"]) == ("zero", "one", "two")
    assert out["passage"]["page"] == 2


# ── ask: elicitation + progress ───────────────────────────────────────────

@pytest.fixture
def fake_agent(monkeypatch):
    def agent(question, doc_id, history=None, temperature=0.2):
        yield {"type": "step", "name": "plan", "sub_questions": ["a?", "b?"]}
        yield {"type": "step", "name": "retrieve", "query": "a?", "best_score": 0.8}
        yield {"type": "token", "text": "Answer "}
        yield {"type": "token", "text": "text."}
        yield {"type": "claims", "claims": [
            {"text": "c1", "supported": "yes", "evidence": "q", "evidence_verified": True},
            {"text": "c2", "supported": "n/a"},
        ]}
        yield {"type": "sources", "sources": [{"doc_id": doc_id, "chunk_id": 0, "page": 1, "score": 0.8,
                                               "rerank_score": 0.8, "text": "src"}]}

    monkeypatch.setattr("services.graph_agent.run_graph_agent", agent)


@pytest.mark.parametrize("mode", MODES)
def test_ask_elicits_document_when_ambiguous(mode, as_owner, fake_agent, library):
    asked, progress = [], []

    async def on_elicit(context, params):
        asked.append(params.message)
        return ElicitResult(action="accept", content={"document": "ai-rmf.pdf"})

    async def on_progress(p, total, message):
        progress.append(message)

    async def go():
        async with Client(srv.server, mode=mode, elicitation_callback=on_elicit) as c:
            return (await c.call_tool("ask", {"question": "What is this?"}, progress_callback=on_progress)).structured_content

    out = run(go)
    assert asked and "nist-csf.pdf" in asked[0]
    assert out["citations"][0]["document_id"] == library["rmf"]
    assert out["answer"] == "Answer text."
    assert [c["verdict"] for c in out["self_check"]] == ["supported", "not in document"]
    assert progress[0].startswith("Split into 2 parts")
    assert out["mode"] == "agent"


def test_ask_does_not_elicit_when_document_given(as_owner, fake_agent, library):
    asked = []

    async def on_elicit(context, params):
        asked.append(params.message)
        return ElicitResult(action="decline")

    async def go():
        async with Client(srv.server, elicitation_callback=on_elicit) as c:
            return (await c.call_tool("ask", {"question": "What?", "document_id": library["csf"]})).structured_content

    out = run(go)
    assert not asked and out["citations"][0]["document_id"] == library["csf"]


def test_ask_declined_choice_is_an_error(as_owner, fake_agent):
    async def on_elicit(context, params):
        return ElicitResult(action="decline")

    async def go():
        async with Client(srv.server, elicitation_callback=on_elicit) as c:
            return await c.call_tool("ask", {"question": "What?"})

    r = run(go)
    assert r.is_error and "decline" in r.content[0].text


# ── verify_answer ─────────────────────────────────────────────────────────

@pytest.mark.parametrize(("labels", "verdict"), [
    (["yes", "yes", "n/a"], "fully supported"),
    (["yes", "yes", "yes", "partial"], "mostly supported"),
    (["yes", "no", "no"], "partly supported"),
    (["no", "no"], "unsupported"),
])
def test_verify_answer_verdicts(monkeypatch, as_owner, labels, verdict):
    claims = [{"text": f"c{i}", "supported": s, "evidence": "e", "evidence_verified": s == "yes"} for i, s in enumerate(labels)]
    monkeypatch.setattr("services.claim_check.check_answer", lambda answer, passages, role="verify": claims)

    async def go():
        async with Client(srv.server) as c:
            return (await c.call_tool("verify_answer", {"answer": "Some answer to check."})).structured_content

    out = run(go)
    assert out["verdict"] == verdict
    assert out["passages_checked"]


def test_verify_answer_reports_checker_failure(monkeypatch, as_owner):
    monkeypatch.setattr("services.claim_check.check_answer", lambda answer, passages, role="verify": None)

    async def go():
        async with Client(srv.server) as c:
            return (await c.call_tool("verify_answer", {"answer": "Some answer to check."})).structured_content

    assert run(go)["verdict"] == "could not check"


# ── Resources, prompts, completions ───────────────────────────────────────

def test_resources(as_owner, library):
    async def go():
        async with Client(srv.server) as c:
            templates = {t.uri_template for t in (await c.list_resource_templates()).resource_templates}
            lib = (await c.read_resource("documind://documents")).contents[0].text
            doc = (await c.read_resource(f"documind://documents/{library['csf']}")).contents[0].text
            bench = (await c.read_resource("documind://benchmark")).contents[0].text
            return templates, lib, doc, bench

    templates, lib, doc, bench = run(go)
    assert "documind://documents/{document_id}/pages/{page}" in templates
    assert "nist-csf.pdf" in lib and "someone-elses.pdf" not in lib
    assert doc.startswith("# nist-csf.pdf") and "Opening of nist-csf.pdf" in doc
    assert '"production_config"' in bench


def test_prompts_render(as_owner, library):
    async def go():
        async with Client(srv.server) as c:
            names = {p.name for p in (await c.list_prompts()).prompts}
            msg = await c.get_prompt("cited_answer", {"question": "Q?", "document_id": library["csf"]})
            return names, msg.messages[0].content.text

    names, text = run(go)
    assert names == {"cited_answer", "compare_documents", "fact_check"}
    assert "verify_answer" in text and library["csf"] in text


def test_document_id_completion(as_owner, library):
    async def go():
        async with Client(srv.server) as c:
            return await c.complete(PromptReference(type="ref/prompt", name="cited_answer"),
                                    {"name": "document_id", "value": "rmf"})

    values = run(go).completion.values
    assert values == [library["rmf"]]


# ── HTTP transport: bearer identity ───────────────────────────────────────

def test_bearer_token_selects_the_library(monkeypatch, library):
    monkeypatch.delenv("DOCUMIND_CLIENT_ID", raising=False)
    seen = {}

    async def fake_next(ctx):
        seen["cid"] = srv.client_id()
        return "ok"

    class Req:
        headers = {"authorization": f"Bearer {OTHER}"}

    class Ctx:
        request = Req()

    assert run(lambda: srv.identify_caller(Ctx(), fake_next)) == "ok"
    assert seen["cid"] == OTHER
    with pytest.raises(srv.NotConnected):
        srv.client_id()  # the binding does not leak past the request


# ── MCP Apps: the card ────────────────────────────────────────────────────

def test_search_ask_and_verify_point_hosts_at_the_card():
    tools = {t.name: t for t in run(lambda: srv.server.list_tools())}
    for name in ("search_documents", "ask", "verify_answer"):
        assert (tools[name].meta or {}).get("ui", {}).get("resourceUri") == srv.CARD_URI
    assert not (tools["list_documents"].meta or {}).get("ui")
    res = {str(r.uri): r for r in run(lambda: srv.server.list_resources())}
    assert res[srv.CARD_URI].mime_type == "text/html;profile=mcp-app"
    html = srv.card()
    assert "__DOCUMIND_WEB__" not in html and "ui/notifications/tool-result" in html
    assert "innerHTML" not in html and "<script src" not in html               # text nodes only, nothing loaded from outside


def test_extract_table_returns_cited_rows_and_csv(monkeypatch, as_owner):
    def run_extraction(docs, request):
        yield {"fields": ["Vendor", "Amount"], "rows": [], "pending": [], "done": 0, "total": 1}
        yield {"fields": ["Vendor", "Amount"], "done": 1, "total": 1, "pending": [],
               "rows": [{"doc_id": docs[0].id, "filename": docs[0].filename,
                         "cells": {"Vendor": {"value": "Acme", "cites": [], "support": "yes"}, "Amount": None}}]}

    monkeypatch.setattr("services.extraction.run", run_extraction)

    async def go():
        async with Client(srv.server) as c:
            return (await c.call_tool("extract_table", {"request": "extract the vendor and amount from each invoice"})).structured_content

    out = run(go)
    assert out["fields"] == ["Vendor", "Amount"] and out["rows"][0]["cells"] == {"Vendor": "Acme", "Amount": None}
    assert out["csv"].splitlines()[0] == "Document,Vendor,Amount" and ",Acme," in out["csv"]


# ── map_document ──────────────────────────────────────────────────────────

MAP = {"nodes": [
    {"id": "csf", "label": "Cybersecurity Framework", "type": "document", "description": "A set of outcomes.", "cites": [{"chunk_id": 0, "page": 4}, {"chunk_id": 1, "page": 2}]},
    {"id": "gov", "label": "GOVERN", "type": "process", "description": "Sets strategy.", "cites": [{"chunk_id": 2, "page": 4}]},
    {"id": "rec", "label": "RECOVER", "type": "process", "description": "Restores services.", "cites": []}],
    "edges": [{"source": "csf", "target": "gov", "label": "includes", "cites": [{"chunk_id": 2, "page": 4}]},
              {"source": "csf", "target": "gone", "label": "left over", "cites": []}]}


def test_a_map_reads_by_name_with_pages_and_drops_dangling_links():
    m = srv._map(MAP, None)
    assert [(c.name, c.kind, c.pages) for c in m.concepts] == [
        ("Cybersecurity Framework", "document", [2, 4]), ("GOVERN", "process", [4]), ("RECOVER", "process", [])]
    assert [(x.source, x.relation, x.target, x.pages) for x in m.links] == [("Cybersecurity Framework", "includes", "GOVERN", [4])]


def test_a_map_can_be_narrowed_to_one_concept():
    m = srv._map(MAP, " govern ")
    assert {c.name for c in m.concepts} == {"GOVERN", "Cybersecurity Framework"} and len(m.links) == 1 and m.total_concepts == 3
    assert [c.name for c in srv._map(MAP, "recover").concepts] == ["RECOVER"]
    with pytest.raises(srv.UserFacingError, match="It has: Cybersecurity Framework, GOVERN, RECOVER"):
        srv._map(MAP, "refunds")


def test_map_document_over_the_wire(as_owner, library, monkeypatch):
    monkeypatch.setattr(srv, "_artifact_payload", lambda cid, doc_id, kind: MAP if (cid, kind) == (OWNER, "map") else pytest.fail("wrong caller"))

    async def go():
        async with Client(srv.server) as c:
            return await c.call_tool("map_document", {"document_id": "any", "about": "GOVERN"})

    r = run(go)
    assert not r.is_error and r.structured_content["links"][0]["relation"] == "includes"


def test_map_document_refuses_a_document_outside_the_library(as_owner, library):
    async def go():
        async with Client(srv.server) as c:
            return await c.call_tool("map_document", {"document_id": "someone-elses"})

    r = run(go)
    assert r.is_error and "No document" in r.content[0].text
