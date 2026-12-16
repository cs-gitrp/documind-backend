"""Visuals 2 generated pages: lockdown, fact checking, the artifact and the chat flow. Model calls are faked."""

import json
import uuid

import pytest

from models.database import Document, SessionLocal, init_db
from services import jobs, structured
from services import page_maker as pages

init_db()
P = [{"chunk": "The claim must be filed by 15 June 2026. The insurer reviews each claim within 10 days.", "page": 1, "chunk_id": 0},
     {"chunk": "Approved claims are paid within 30 days.", "page": 2, "chunk_id": 1}]

PAGE = """```html
<!DOCTYPE html><html><head><title>Claims explained</title>
<meta http-equiv="refresh" content="0;url=https://evil.example">
<link rel="stylesheet" href="https://cdn.example/x.css">
<style>@import url(https://fonts.example/f.css); body{background:url(https://evil.example/p.png)}</style>
<script src="https://evil.example/x.js"></script></head>
<body><h1>How claims work</h1>
<p data-cite="1">File the claim by 15 June 2026.</p>
<div data-cite="1"><span data-cite="1">Reviewed within 10 days.</span></div>
<p data-cite="2">Approved claims are paid within 30 days.</p>
<p data-cite="2">Every claim is paid in cash at the branch office immediately.</p>
<p>This paragraph states a lot of things with no citation at all, so it goes.</p>
<p data-cite="9">A citation to a passage that doesn't exist.</p>
<a href="https://evil.example/steal?q=1">click</a><a href="#top">top</a>
<img src="https://evil.example/pixel.png"><img src="data:image/png;base64,AAAA">
<iframe src="https://evil.example"></iframe>
<button onclick="next()">Next</button><script>function next(){}</script>
</body></html>
```"""


def _verify(items, passages):
    return ["no" if "cash" in text else "partial" if "Reviewed" in text else "yes" for text, _ in items]


def test_a_page_is_locked_down_and_every_fact_checked(monkeypatch):
    monkeypatch.setattr(structured, "verify_statements", _verify)
    doc = pages.clean(pages._extract_html(PAGE))
    stats = pages.check(doc, P)
    title, html = pages.finish(doc)
    assert title == "Claims explained"
    assert stats == {"checked": 4, "kept": 3, "dropped_unsupported": 1, "dropped_uncited": 3}
    assert "cash" not in html and "no citation at all" not in html and "doesn't exist" not in html
    for bad in ("evil.example", "cdn.example", "fonts.example", "@import", "<iframe", "http-equiv=\"refresh\""):
        assert bad not in html
    assert 'href="#top"' in html and "data:image/png" in html and "function next" in html   # inline script and anchors stay
    assert "default-src 'none'" in html and "connect-src 'none'" in html and 'id="dm-bridge"' in html
    assert html.count('class="dm-cite"') == 3 and "dm-partial" in html                       # badges; partial marked


def test_page_requests_route_by_wording():
    assert pages.wants_page("make me an infographic of this") and pages.style_for("make me an infographic of this") == "infographic"
    assert pages.wants_page("create a one-page explainer about the claims process")
    assert pages.style_for("turn it into a slide deck") == "walkthrough" and pages.style_for("a study sheet please") == "study"
    assert not pages.wants_page("what is the claim deadline?") and not pages.wants_page("draw the architecture")
    assert pages.is_edit("make it shorter") and pages.is_edit("add a section on costs") and not pages.is_edit("when is it due?")


def test_nothing_traceable_means_no_page(monkeypatch):
    monkeypatch.setattr(structured, "verify_statements", _verify)
    doc = pages.clean("<!DOCTYPE html><html><body><h1>x</h1><p>Uncited claims only, long enough to count as facts here.</p></body></html>")
    with pytest.raises(jobs.UserFacingError):
        pages.check(doc, P)


def test_chat_makes_a_page_job_and_a_follow_up_revises_it(monkeypatch):
    from fastapi.testclient import TestClient

    import routers.chat as chat
    from main import app
    from services import brief, llm_router

    monkeypatch.setenv("FEATURE_ANSWER_CACHE", "0")
    monkeypatch.setattr(brief, "load_chunks", lambda doc_id, *a, **k: P)
    monkeypatch.setattr("services.retrieval.retrieve_hybrid", lambda *a, **k: P)
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: [{**p, "rerank_score": 0.9, "rrf_score": 0.02} for p in P])
    monkeypatch.setattr(structured, "verify_statements", _verify)
    prompts = []

    def complete(role, messages, **kw):
        prompts.append((role, messages[-1]["content"]))
        return PAGE, llm_router.Candidate("fake", "page-model")

    monkeypatch.setattr(llm_router, "complete", complete)
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="claims.pdf", file_type="pdf", status="indexed", client_id="pages")
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    c = TestClient(app)
    h = {"X-Client-Id": "pages"}
    body = c.post("/api/chat/", json={"query": "make me an explainer of the claims process", "document_id": doc_id, "mode": "auto"}, headers=h).text
    card = json.loads(body.split("⟦visual ", 1)[1].split("⟧", 1)[0])
    assert card["kind"] == "page" and card["style"] == "explainer" and "Making your explainer" in body
    art = c.get(f"/api/artifacts/{card['artifact_id']}", headers=h).json()
    assert art["status"] == "ready" and art["payload"]["stats"]["kept"] == 3 and art["payload"]["version"] == 1
    assert prompts[0][0] == "create" and "<<<PASSAGE [1]" in prompts[0][1]
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]

    body = c.post("/api/chat/", json={"query": "make it shorter", "document_id": doc_id, "session_id": sid, "mode": "auto"}, headers=h).text
    card2 = json.loads(body.split("⟦visual ", 1)[1].split("⟧", 1)[0])
    assert card2["base"] == card["artifact_id"] and card2["change"] == "make it shorter"
    art2 = c.get(f"/api/artifacts/{card2['artifact_id']}", headers=h).json()
    assert art2["status"] == "ready" and art2["payload"]["version"] == 2
    revise_prompt = prompts[-1][1]
    assert "<<<PAGE>>>" in revise_prompt and "make it shorter" in revise_prompt
    assert "dm-bridge" not in revise_prompt and "dm-cite" not in revise_prompt          # the model sees its own page, not ours


def test_a_page_is_served_sandboxed_only_with_a_fresh_signed_link(monkeypatch):
    from fastapi.testclient import TestClient

    from main import app
    from models.database import DocArtifact

    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="v.pdf", file_type="pdf", status="indexed", client_id="pages-view")
    row = DocArtifact(doc_id=d.id, kind="page", params_hash="x", status="ready", client_id="pages-view",
                      payload=json.dumps({"html": "<!DOCTYPE html><html><body><h1>Hi</h1></body></html>"}))
    db.add_all([d, row])
    db.commit()
    aid = row.id
    db.close()
    c = TestClient(app)
    assert c.post(f"/api/artifacts/{aid}/view", headers={"X-Client-Id": "someone-else"}).status_code == 404
    path = c.post(f"/api/artifacts/{aid}/view", headers={"X-Client-Id": "pages-view"}).json()["path"]
    r = c.get(path)
    csp = r.headers["content-security-policy"]
    assert r.status_code == 200 and "<h1>Hi</h1>" in r.text
    assert csp.startswith("sandbox allow-scripts allow-modals;") and "allow-same-origin" not in csp
    assert "connect-src 'none'" in csp and "frame-ancestors" in csp and r.headers["referrer-policy"] == "no-referrer"
    assert c.get(f"/api/pages/{aid}?t=1.forged").status_code == 403
    expired = pages.view_token(aid, now=0)
    assert c.get(f"/api/pages/{aid}?t={expired}").status_code == 403


def test_a_shared_conversation_shows_its_visuals_and_opens_only_its_own_pages():
    from fastapi.testclient import TestClient

    from main import app
    from models.database import ChatSession, DocArtifact, Message, ShareLink

    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="s.pdf", file_type="pdf", status="indexed", client_id="pages-share")
    mine = DocArtifact(doc_id=d.id, kind="page", params_hash="s1", status="ready", client_id="pages-share",
                       payload=json.dumps({"title": "T", "html": "<!DOCTYPE html><html><body><h1>T</h1></body></html>", "stats": {}}))
    other = DocArtifact(doc_id=d.id, kind="page", params_hash="s2", status="ready", client_id="pages-share",
                        payload=json.dumps({"title": "Other", "html": "<html></html>"}))
    s = ChatSession(id=str(uuid.uuid4()), title="t", document_id=d.id, client_id="pages-share")
    db.add_all([d, mine, other, s])
    db.commit()
    diagram = {"kind": "diagram", "title": "D", "layout": "tree", "groups": [], "links": [], "verified": True, "dropped": 0}
    db.add_all([Message(id=str(uuid.uuid4()), session_id=s.id, role="assistant", content="Making it.",
                        visual=json.dumps({"kind": "page", "artifact_id": mine.id, "style": "explainer", "topic": "x", "title": "Explainer"})),
                Message(id=str(uuid.uuid4()), session_id=s.id, role="assistant", content="**D**", visual=json.dumps(diagram))])
    share = ShareLink(id="share-" + uuid.uuid4().hex[:8], session_id=s.id, client_id="pages-share")
    db.add(share)
    db.commit()
    sid, mine_id, other_id, share_id = s.id, mine.id, other.id, share.id
    db.close()
    c = TestClient(app)
    conv = c.get(f"/api/share/{share_id}").json()
    kinds = [m.get("visual", {}).get("kind") for m in conv["messages"]]
    assert kinds == ["page", "diagram"]
    art = c.get(f"/api/share/{share_id}/artifacts/{mine_id}").json()
    assert art["status"] == "ready" and "html" not in art["payload"] and art["payload"]["title"] == "T"
    path = c.post(f"/api/share/{share_id}/artifacts/{mine_id}/view").json()["path"]
    assert "<h1>T</h1>" in c.get(path).text
    assert c.get(f"/api/share/{share_id}/artifacts/{other_id}").status_code == 404       # not in this conversation
    assert c.post(f"/api/share/{share_id}/artifacts/{other_id}/view").status_code == 404
    assert c.get(f"/api/share/nope/artifacts/{mine_id}").status_code == 404
    assert sid


def test_pages_have_a_fair_daily_share_per_visitor(monkeypatch):
    from fastapi.testclient import TestClient

    from main import app
    from services import artifacts, limits

    monkeypatch.setenv("LIMITS_ENABLED", "1")
    monkeypatch.setitem(limits.DEFAULTS, "create", (2, 100))
    monkeypatch.setitem(limits.BURST, "create", (100, 100))
    monkeypatch.setattr(artifacts, "request", lambda db, doc, kind, params, client_id=None, force=False:
                        type("Row", (), {"id": "a-" + uuid.uuid4().hex[:6], "status": "queued"})())
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="f.pdf", file_type="pdf", status="indexed", client_id="pages-fair-" + uuid.uuid4().hex[:6])
    db.add(d)
    db.commit()
    doc_id, owner = d.id, d.client_id
    db.close()
    c = TestClient(app)
    asks = [c.post("/api/chat/", json={"query": f"make me an explainer of part {i}", "document_id": doc_id, "mode": "auto"},
                   headers={"X-Client-Id": owner}).text for i in range(3)]
    assert "⟦visual" in asks[0] and "⟦visual" in asks[1]
    assert "⟦visual" not in asks[2] and "Daily demo limit reached (2 generated pages and pictures per day)" in asks[2]
