"""PRD 2.2: the Telegram bot (services/telegram.py, routers/telegram.py). The Bot API is faked: nothing leaves."""

import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import telegram

init_db()
client = TestClient(app)


@pytest.fixture
def bot(monkeypatch):
    """A configured bot whose Bot API calls are recorded; returns the list of sent messages."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test")
    monkeypatch.setenv("TELEGRAM_BOT_USERNAME", "DocuMindTestBot")
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "s3cret-value")
    sent: list[dict] = []

    def fake_api(method, **params):
        if method == "sendMessage":
            sent.append(params)
        return {}

    monkeypatch.setattr(telegram, "api", fake_api)
    telegram._seen.clear()
    return sent


def update(chat_id: int, **message) -> dict:
    return {"update_id": uuid.uuid4().int % 10**9, "message": {"chat": {"id": chat_id, "type": "private"}, **message}}


def linked_chat(bot) -> tuple[int, str]:
    owner, chat = f"web-{uuid.uuid4()}", uuid.uuid4().int % 10**9
    url = client.post("/api/telegram/link", headers={"X-Client-Id": owner}).json()["url"]
    telegram.handle(update(chat, text="/start " + url.split("start=")[1]))
    bot.clear()
    return chat, owner


# ── Linking ──

def test_off_without_a_token(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    assert client.get("/api/telegram/status", headers={"X-Client-Id": "x"}).json() == {"enabled": False, "bot": None, "linked": 0}
    assert client.post("/api/telegram/link", headers={"X-Client-Id": "x"}).status_code == 404
    assert client.post("/api/telegram/webhook", json={}).status_code == 404


def test_deep_link_links_the_chat_once(bot):
    owner, chat = f"web-{uuid.uuid4()}", 555001
    r = client.post("/api/telegram/link", headers={"X-Client-Id": owner}).json()
    assert r["url"].startswith("https://t.me/DocuMindTestBot?start=") and r["expires_in"] == 600
    code = r["url"].split("start=")[1]
    assert len(code) == 8 and "-" not in code                         # deep-link payloads allow [A-Za-z0-9_-]

    telegram.handle(update(chat, text=f"/start {code}"))
    assert "Linked" in bot[-1]["text"] and bot[-1]["parse_mode"] == "HTML"
    assert telegram.client_for(str(chat)) == owner
    assert client.get("/api/telegram/status", headers={"X-Client-Id": owner}).json() == {
        "enabled": True, "bot": "DocuMindTestBot", "linked": 1}

    other = 555002
    telegram.handle(update(other, text=f"/start {code}"))           # single use
    assert "expired" in bot[-1]["text"] and telegram.client_for(str(other)) is None


def test_unlinked_chats_are_told_how_to_link_and_groups_are_ignored(bot):
    telegram.handle(update(555003, text="what is the deadline?"))
    assert "Settings → Telegram" in bot[-1]["text"]
    n = len(bot)
    telegram.handle({"update_id": 1, "message": {"chat": {"id": -100, "type": "group"}, "text": "hi"}})
    assert len(bot) == n


def test_unlink_from_the_chat_and_from_settings(bot):
    chat, owner = linked_chat(bot)
    telegram.handle(update(chat, text="/unlink"))
    assert "Disconnected" in bot[-1]["text"] and telegram.client_for(str(chat)) is None

    chat, owner = linked_chat(bot)
    assert client.delete("/api/telegram/link", headers={"X-Client-Id": owner}).json() == {"unlinked": 1}
    assert telegram.client_for(str(chat)) is None


# ── Webhook ──

def test_webhook_checks_the_secret_and_handles_each_update_once(bot, monkeypatch):
    seen = []
    monkeypatch.setattr(telegram, "handle", lambda u: seen.append(u["update_id"]))
    body = {"update_id": 777, "message": {"chat": {"id": 1, "type": "private"}, "text": "hi"}}
    assert client.post("/api/telegram/webhook", json=body).status_code == 403
    assert client.post("/api/telegram/webhook", json=body, headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"}).status_code == 403
    ok = {"X-Telegram-Bot-Api-Secret-Token": "s3cret-value"}
    assert client.post("/api/telegram/webhook", json=body, headers=ok).json() == {"ok": True}
    assert client.post("/api/telegram/webhook", json=body, headers=ok).json() == {"ok": True}   # Telegram resends
    assert seen == [777]


# ── Answers ──

def test_a_question_gets_a_cited_answer_with_only_the_cited_sources(bot, monkeypatch):
    chat, owner = linked_chat(bot)
    db = SessionLocal()
    db.add(Document(id=str(uuid.uuid4()), filename="Lease <2024>.pdf", file_type="pdf", file_size=10,
                    status="indexed", client_id=owner))
    db.commit()
    db.close()
    chunks = [
        {"chunk_id": 0, "page": 3, "chunk": "Rent is due on the 5th.", "doc_id": "a", "doc_name": "Lease <2024>.pdf", "rerank_score": 0.9},
        {"chunk_id": 1, "page": 7, "chunk": "Pets need consent.", "doc_id": "a", "doc_name": "Lease <2024>.pdf", "rerank_score": 0.5},
    ]
    from services import library_search, llm_router

    monkeypatch.setattr(library_search, "search", lambda docs, q, top_k=5, **k: chunks)
    monkeypatch.setattr(llm_router, "complete", lambda *a, **k: ("**Rent** is due on the 5th [1].", {}))
    telegram.handle(update(chat, text="when is rent due?"))
    text = bot[-1]["text"]
    assert "<b>Rent</b> is due on the 5th [1]." in text
    assert "[1] Lease &lt;2024&gt;.pdf, p. 3" in text and "p. 7" not in text


def test_an_answer_without_markers_lists_each_page_once():
    chunks = [{"doc_name": "a.pdf", "page": 1}, {"doc_name": "a.pdf", "page": 1}, {"doc_name": "b.pdf", "page": 2}]
    assert telegram.sources_footer(chunks, "No markers here.") == "\n\n<b>Sources</b>\n• a.pdf, p. 1\n• b.pdf, p. 2"


def test_the_bots_token_is_never_logged(monkeypatch, caplog):
    """11 Dec: httpx logs each request's address at INFO, and Telegram's address holds the token."""
    import logging

    import httpx

    real = httpx.Client
    offline = httpx.MockTransport(lambda req: httpx.Response(200, json={"ok": True, "result": {"file_path": "x"}}))
    monkeypatch.setattr(httpx._api, "Client", lambda **k: real(transport=offline))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:test-token")
    with caplog.at_level(logging.INFO):
        assert telegram.api("getFile", file_id="1") == {"file_path": "x"}                  # a real request, just not sent
        assert telegram.download("1") is not None
        monkeypatch.setattr(httpx._api, "Client", lambda **k: real(transport=httpx.MockTransport(lambda req: httpx.Response(500))))
        telegram.api("getFile", file_id="1")
        telegram.download("1")
    assert "test-token" not in caplog.text


@pytest.mark.parametrize("says,shown", [("Sam compares the leases by 15 December [1].", True),
                                        ("I cannot find this information in the provided document.", False)])
def test_a_weak_match_is_read_before_giving_up(bot, monkeypatch, says, shown):
    chat, owner = linked_chat(bot)
    db = SessionLocal()
    db.add(Document(id=str(uuid.uuid4()), filename="a.pdf", file_type="pdf", file_size=1, status="indexed", client_id=owner))
    db.commit()
    db.close()
    from services import library_search, llm_router

    monkeypatch.setattr(library_search, "search", lambda docs, q, top_k=5, **k: [
        {"chunk_id": 0, "page": 1, "chunk": "x", "doc_id": "a", "doc_name": "a.pdf", "rerank_score": 0.01}])
    monkeypatch.setattr(llm_router, "complete", lambda *a, **k: (says, {}))
    telegram.handle(update(chat, text="what does Sam have to do?"))
    assert ("15 December" in bot[-1]["text"]) is shown and ("couldn't find" in bot[-1]["text"]) is not shown


def test_deadlines_reach_the_model_by_their_dates(bot, monkeypatch):
    chat, owner = linked_chat(bot)
    db = SessionLocal()
    db.add(Document(id=str(uuid.uuid4()), filename="plan.txt", file_type="txt", file_size=1, status="indexed", client_id=owner))
    db.commit()
    db.close()
    from services import library_search, llm_router

    asked = []
    monkeypatch.setattr(library_search, "search", lambda docs, q, top_k=5, **k: [])
    monkeypatch.setattr("services.retrieval._load_index_and_meta", lambda doc_id: (None, {"chunks": ["Quiz on Friday 18 December."], "pages": [1]}))
    monkeypatch.setattr(llm_router, "complete", lambda role, m, **k: asked.append(m[-1]["content"]) or ("Quiz on 18 December [1].", {}))
    telegram.handle(update(chat, text="what deadlines do I have?"))
    assert "18 December" in bot[-1]["text"] and "Quiz on Friday 18 December." in asked[0] and "Today is" in asked[0]


def test_a_voice_note_is_transcribed_shown_and_answered(bot, monkeypatch):
    chat, owner = linked_chat(bot)
    from services import voice

    monkeypatch.setattr(telegram, "download", lambda file_id, limit=0: b"OggS...")
    monkeypatch.setattr(voice, "transcribe", lambda audio, name: {"text": "when is rent due?"})
    monkeypatch.setattr(telegram, "answer", lambda cid, q: f"answer for {cid}: {q}")
    telegram.handle(update(chat, voice={"file_id": "v1", "duration": 3}))
    assert bot[-2]["text"] == "🎙 <i>when is rent due?</i>"
    assert bot[-1]["text"] == f"answer for {owner}: when is rent due?"


def test_a_document_sent_to_the_bot_joins_the_library(bot, monkeypatch):
    chat, owner = linked_chat(bot)
    monkeypatch.setattr(telegram, "download", lambda file_id, limit=0: b"The rent is due on the fifth of every month.")
    telegram.handle(update(chat, document={"file_id": "d1", "file_name": "notes.txt"}))
    assert "Added <b>notes.txt</b>" in bot[-1]["text"]
    db = SessionLocal()
    doc = db.query(Document).filter(Document.client_id == owner).one()
    db.close()
    assert doc.filename == "notes.txt" and doc.origin == "telegram"

    telegram.handle(update(chat, document={"file_id": "d2", "file_name": "tool.exe"}))
    assert "isn't supported" in bot[-1]["text"]


# ── Formatting ──

def test_markdown_becomes_safe_telegram_html():
    out = telegram.to_html("## Terms\n- **Rent** <script> due *monthly*\n- use `x<y`")
    assert out == "<b>Terms</b>\n• <b>Rent</b> &lt;script&gt; due <i>monthly</i>\n• use <code>x&lt;y</code>"


def test_long_answers_split_under_the_limit_without_breaking_tags():
    text = ("<b>" + "word " * 30 + "</b>\n\n") * 60
    parts = telegram.split(text, 500)
    assert all(len(p) <= 500 for p in parts) and "".join(parts).count("<b>") == 60
    assert all(p.count("<b>") == p.count("</b>") for p in parts)
