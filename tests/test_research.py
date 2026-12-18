"""Deep research: a plan, gathered per sub-question (web only where the library is weak), checked findings with
report-wide source numbers, a summary with disagreements, all streamed as snapshots."""

import json
import uuid

from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import research, structured

init_db()
client = TestClient(app)

TEXT = {
    "policy.pdf": ["Staff may work remotely up to three days a week.", "Remote staff get a 500 dollar home office allowance."],
    "handbook.pdf": ["Remote work requires manager approval.", "The allowance is 300 dollars for part-time staff."],
}


def _setup(monkeypatch):
    owner = "research-" + uuid.uuid4().hex[:8]
    db = SessionLocal()
    ids = {}
    for name in TEXT:
        d = Document(id=str(uuid.uuid4()), filename=name, file_type="pdf", status="indexed", client_id=owner)
        db.add(d)
        ids[d.id] = name
    db.commit()
    db.close()
    monkeypatch.setattr("services.retrieval.retrieve_hybrid", lambda doc_id, q, top_k=5, **k: [
        {"chunk": t, "page": i + 1, "chunk_id": i, "rrf_score": 0.5} for i, t in enumerate(TEXT[ids[doc_id]])])
    # the allowance question is well covered by the library; "history of remote work" isn't (rerank 0.1)
    monkeypatch.setattr("services.retrieval._rerank", lambda q, cands, top_k: [
        {**c, "rerank_score": 0.1 if "history" in q else 0.8} for c in cands][:top_k])
    monkeypatch.setattr("services.llm_router.complete", lambda role, msgs, **k: (json.dumps(
        {"title": "Remote work at the company", "questions": ["What is the remote work allowance?", "What is the history of remote work?"]}),
        type("C", (), {"provider": "fake", "model": "fake"})()))
    web_asked = []
    monkeypatch.setattr(research, "_web_passages", lambda q: web_asked.append(q) or [
        {"chunk": "Remote work became common after 2020.", "title": "Remote work", "url": "https://en.wikipedia.org/wiki/Remote_work",
         "site": "en.wikipedia.org", "provider": "wikipedia", "origin": "web"}])
    monkeypatch.setattr(research, "_app_pages", lambda owner, q: [])

    def gen(schema, task, passages, **k):
        if schema is research.Summary:
            return structured.Result(data=research.Summary(
                points=[research.Finding(text="Allowances differ by contract type.", cites=[1, 2])],
                conflicts=[research.Finding(text="The policy says 500 dollars, the handbook 300 for part-time staff.", cites=[1, 2])]), verified=True)
        return structured.Result(data=research.Section(findings=[research.Finding(text=f"Finding from: {passages[-1]['chunk']}", cites=[len(passages)])]),
                                 verified=True)

    monkeypatch.setattr(structured, "generate", gen)
    return owner, web_asked


def test_research_plans_gathers_and_writes_a_cited_report(monkeypatch):
    owner, web_asked = _setup(monkeypatch)
    body = client.post("/api/chat/", json={"query": "do a deep research on our remote work policies", "mode": "auto"},
                       headers={"X-Client-Id": owner}).text
    snaps = [json.loads(s.split("⟧", 1)[0]) for s in body.split("⟦visual ")[1:]]
    statuses = [s["status"] for s in snaps]
    assert statuses[0] == "planning" and "researching" in statuses and "writing" in statuses and statuses[-1] == "done"
    r = snaps[-1]
    assert r["title"] == "Remote work at the company" and [s["q"] for s in r["steps"]] == [
        "What is the remote work allowance?", "What is the history of remote work?"]
    assert web_asked == ["What is the history of remote work?"]                    # the web only where the library is weak
    origins = {s["origin"] for s in r["sources"]}
    ns = [s["n"] for s in r["sources"]]
    assert origins == {"doc", "web"} and ns == sorted(set(ns))                     # only cited sources, numbers kept
    cited = {c for sec in r["sections"] for f in sec["findings"] for c in f["cites"]}
    assert cited <= set(ns)
    web_n = next(s["n"] for s in r["sources"] if s["origin"] == "web")
    assert r["sections"][1]["findings"][0]["cites"] == [web_n]                       # local numbers mapped to report-wide ones
    assert r["conflicts"] and "## Where sources disagree" in body and "## Sources" in body
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]
    saved = client.get(f"/api/chat/sessions/{sid}", headers={"X-Client-Id": owner}).json()[-1]
    assert saved["visual"]["kind"] == "research" and saved["visual"]["status"] == "done"


def test_research_routing():
    assert research.wants_research("do a deep dive into the contract risks")
    assert research.wants_research("investigate why sales dropped")
    assert not research.wants_research("what is the rent?")
