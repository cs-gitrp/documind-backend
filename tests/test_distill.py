"""Distill: what DocuMind offers for training, and that a deletion always arrives. No network."""

import datetime as dt
from types import SimpleNamespace as NS

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

import services.llm_router as router
from models.database import ChatSession, Document, Message, SessionLocal, init_db
from services import distill, tracing
from services.connectors import apps_search
from services.distill import DistillEarlier, DistillForget

ME = "distill-test-browser"


@pytest.fixture
def on(monkeypatch):
    init_db()
    monkeypatch.setenv("DISTILL_BASE_URL", "http://distill.test/v1")
    monkeypatch.setenv("DISTILL_API_KEY", "dk")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("LLM_PROVIDERS", "distill,groq")
    monkeypatch.setattr(apps_search, "ready_apps", lambda owner: [])
    monkeypatch.setattr(distill, "flush_soon", lambda: None)
    router._cooldown.clear()
    router._failures.clear()
    with SessionLocal() as db:
        db.query(DistillForget).delete()
        db.query(DistillEarlier).delete()
        db.commit()
    yield monkeypatch
    tracing.bind(None)
    router._cooldown.clear()
    router._failures.clear()


def waiting():
    with SessionLocal() as db:
        return sorted((r.kind, r.value) for r in db.query(DistillForget))


def links(document=None, session="s-none", owner=ME):
    with SessionLocal() as db:
        return distill.links(db, owner, session, document or NS(id="d1", source_url=None))


# ── what is offered ──

def test_a_chat_over_an_uploaded_document_can_be_kept_and_found_again(on):
    got = links()
    assert got["X-Distill-Capture"] == "content"
    assert (got["X-Distill-Conversation"], got["X-Distill-Sources"]) == ("s-none", "d1")
    assert got["X-Distill-User"] == tracing.anonymous_user(ME) and ME not in str(got)


@pytest.mark.parametrize("url", [
    "https://drive.google.com/file/d/abc/view", "https://docs.google.com/document/d/abc/edit",
    "http://drive.usercontent.google.com/x", "https://lh3.googleusercontent.com/x",
])
def test_nothing_from_google_drive_is_offered(on, url):
    assert links(NS(id="d1", source_url=url)) == {}


def test_a_web_page_that_only_mentions_google_is_fine(on):
    assert links(NS(id="d1", source_url="https://example.com/google.com/"))["X-Distill-Capture"] == "content"


def test_nothing_is_offered_when_a_connected_app_may_answer_or_did(on):
    on.setattr(apps_search, "ready_apps", lambda owner: ["calendar"])
    assert links() == {}
    on.setattr(apps_search, "ready_apps", lambda owner: [])
    with SessionLocal() as db:
        db.add(ChatSession(id="s-apps", client_id=ME))
        db.add(Message(id="m-apps", session_id="s-apps", role="assistant",
                       content="Not covered.\n\n**From your connected apps** · not from your document\n\nDentist at 5"))
        db.commit()
    assert links(session="s-apps") == {}


def test_in_doubt_nothing_is_offered(on):
    def broken(owner):
        raise RuntimeError("store down")

    on.setattr(apps_search, "ready_apps", broken)
    assert links() == {}
    assert links(owner=None) == {}


def test_every_label_the_chat_uses_for_connected_apps_is_recognised():
    from routers.chat import APPS_LABEL, NOTION_LABEL

    assert "**From your connected apps**" in APPS_LABEL and "**From your Notion**" in NOTION_LABEL


def test_a_call_outside_a_chat_sends_counts_only(on):
    tracing.bind(None)
    assert distill.headers("vision") == {"X-Distill-Task": "vision", "X-Distill-Capture": "metadata"}
    trace = tracing.RequestTrace("chat.library")
    tracing.bind(trace)
    assert distill.headers("plan") == {"X-Distill-Task": "plan", "X-Distill-Capture": "metadata",
                                       "X-Distill-Run": trace.run_id}


# ── the router ──

def client(log, name, fail=None):
    def create(model, messages, stream, **kw):
        log.append((name, model, kw))
        if fail:
            raise fail
        return NS(choices=[NS(message=NS(content=f"hi from {name}"))])
    return NS(chat=NS(completions=NS(create=create)))


def test_calls_carry_the_run_and_the_prompt_is_unchanged(on):
    log = []
    on.setattr(router, "_client", lambda provider, retries: client(log, provider))
    trace = tracing.RequestTrace("chat.rag")
    trace.distill = links()
    tracing.bind(trace)
    text, served = router.complete("rewrite", [{"role": "user", "content": "q"}], max_tokens=10)
    assert (text, served.provider) == ("hi from distill", "distill")
    name, model, kw = log[0]
    assert kw["reasoning_effort"] == "low" and model == router.PROVIDERS["groq"].models["rewrite"][0]
    assert kw["extra_headers"]["X-Distill-Run"] == trace.run_id and kw["extra_headers"]["X-Distill-Task"] == "rewrite"


def test_when_distill_is_down_groq_answers_after_one_knock(on):
    log = []
    down = openai.APIConnectionError(request=httpx.Request("POST", "http://distill.test"))
    on.setattr(router, "_client", lambda provider, retries: client(log, provider, down if provider == "distill" else None))
    text, served = router.complete("answer", [{"role": "user", "content": "q"}])
    assert (text, served.provider) == ("hi from groq", "groq")
    assert [name for name, _, _ in log] == ["distill", "groq"]
    assert "extra_headers" not in log[1][2]


def test_without_distill_nothing_changes(monkeypatch):
    for name in ("DISTILL_BASE_URL", "DISTILL_API_KEY", "LLM_PROVIDERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert "distill" not in router.enabled_providers()
    monkeypatch.setenv("LLM_PROVIDERS", "distill,groq")
    assert router.enabled_providers() == ["groq"]
    init_db()
    with SessionLocal() as db:
        before = db.query(DistillForget).count()
        distill.forget(db, "source", ["d1"])
        db.commit()
        assert db.query(DistillForget).count() == before
        assert distill.links(db, ME, "s", NS(id="d1", source_url=None)) == {}


# ── deletions ──

def add_document(doc_id, owner=ME):
    with SessionLocal() as db:
        db.add(Document(id=doc_id, filename="a.txt", file_type="txt", client_id=owner, status="ready"))
        db.commit()


def test_every_way_to_delete_is_written_down(on):
    from main import app

    api = TestClient(app)
    head = {"X-Client-Id": ME}
    add_document("dd-1")
    assert api.delete("/api/documents/dd-1", headers=head).status_code == 200
    with SessionLocal() as db:
        db.add(ChatSession(id="ss-1", client_id=ME))
        db.commit()
    assert api.delete("/api/chat/sessions/ss-1", headers=head).status_code == 200
    add_document("dd-2")
    assert api.delete("/api/settings/storage", headers=head).status_code == 200
    assert waiting() == [("conversation", "ss-1"), ("source", "dd-1"), ("source", "dd-2"),
                         ("user", tracing.anonymous_user(ME))]


def test_deleting_an_account_reaches_its_documents_chats_and_person(on):
    from services import accounts

    on.setattr(accounts, "is_account", lambda user_id: True)
    owner = "distill-test-account"
    add_document("dd-3", owner)
    with SessionLocal() as db:
        db.add(ChatSession(id="ss-3", client_id=owner))
        db.commit()
    accounts.delete_account(owner)
    assert waiting() == [("conversation", "ss-3"), ("source", "dd-3"), ("user", tracing.anonymous_user(owner))]


def codes(*owners):
    return sorted(("user", tracing.anonymous_user(o)) for o in owners)


def test_deleting_an_account_reaches_what_was_recorded_before_signing_in(on):
    """The library moved from an extension's browser to this one, and from here into an account; its rows are gone."""
    from services import accounts

    on.setattr(accounts, "is_account", lambda user_id: user_id.startswith("account"))
    accounts.bring_over("first-browser", "extension-browser")
    accounts.claim_device("account-1", "first-browser")
    accounts.claim_device("account-1", "first-browser")   # every sign-in does this again
    accounts.delete_account("account-1")
    assert waiting() == codes("account-1", "first-browser", "extension-browser")
    with SessionLocal() as db:
        assert not db.query(DistillEarlier).count()


def test_deleting_everything_reaches_it_too_and_only_ones_own(on):
    from main import app
    from services import accounts

    accounts.bring_over(ME, "extension-browser")
    accounts.bring_over("someone-else", "their-browser")
    assert TestClient(app).delete("/api/settings/storage", headers={"X-Client-Id": ME}).status_code == 200
    assert waiting() == codes(ME, "extension-browser")
    with SessionLocal() as db:
        assert [r.owner for r in db.query(DistillEarlier)] == ["someone-else"]


def test_an_earlier_code_is_kept_no_longer_than_the_records(on):
    from services import accounts

    with SessionLocal() as db:
        old = dt.datetime.now(dt.timezone.utc) - distill.KEPT - dt.timedelta(days=1)
        db.add(DistillEarlier(owner="long-ago", code="abc", created_at=old))
        db.commit()
    accounts.bring_over(ME, "extension-browser")
    with SessionLocal() as db:
        assert [r.owner for r in db.query(DistillEarlier)] == [ME]


def test_a_move_that_fails_leaves_no_code_behind(on):
    from services import accounts, team

    def broken(*a):
        raise RuntimeError("the database went away")

    on.setattr(team, "merge_client", broken)
    with pytest.raises(RuntimeError):
        accounts.bring_over(ME, "extension-browser")
    with SessionLocal() as db:
        assert not db.query(DistillEarlier).count()


def answering(monkeypatch, handler):
    real = httpx.Client
    monkeypatch.setattr(distill.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


def write_down(*values):
    with SessionLocal() as db:
        distill.forget(db, "source", list(values))
        db.commit()


def test_a_deletion_is_sent_until_it_is_confirmed(on):
    seen = []
    status = [503]

    def handler(request):
        seen.append((str(request.url), request.headers["authorization"], request.content))
        return httpx.Response(status[0], json={})

    answering(on, handler)
    write_down("a", "b")
    assert distill.flush() == 0 and len(waiting()) == 2
    status[0] = 200
    assert distill.flush() == 2 and waiting() == []
    assert seen[-1][0] == "http://distill.test/v1/forget" and seen[-1][1] == "Bearer dk"


def test_a_deletion_survives_distill_being_unreachable(on):
    def handler(request):
        raise httpx.ConnectError("down")

    answering(on, handler)
    write_down("a")
    assert distill.flush() == 0 and waiting() == [("source", "a")]


def test_one_refused_deletion_does_not_hold_up_the_rest(on):
    answering(on, lambda request: httpx.Response(400 if b'"bad"' in request.content else 200, json={}))
    write_down("bad", "good")
    assert distill.flush() == 1 and waiting() == [("source", "bad")]
