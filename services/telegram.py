"""
PRD 2.2: ask your library from Telegram (TRD §6 S4+).

Linking reuses D4 pairing: the web app makes a pairing code and opens t.me/<bot>?start=<code>. Telegram sends
"/start <code>" to the bot, the code is claimed (single-use, 10 minutes), and that chat is linked to the browser's
anonymous library. No phone number or Telegram profile is stored: only the chat id and the client id it maps to.

In a linked chat:
  * a text message is a question over the whole library (the same pooled search, prompt and output guard as the
    web app's library chat), answered with numbered citations and a source list;
  * a voice note is transcribed (services/voice.py), shown back, and answered the same way;
  * a PDF, DOCX or TXT (or a photo, when image documents are on) is added to the library through the same queue
    as an upload;
  * /docs lists the library, /unlink forgets the chat, /help explains.

Updates arrive by webhook (POST /api/telegram/webhook, checked against the secret Telegram echoes in the
X-Telegram-Bot-Api-Secret-Token header) or, for local runs without a public URL, by long polling:
    python -m services.telegram poll
    python -m services.telegram set-webhook https://<api host>
The bot is off unless TELEGRAM_BOT_TOKEN is set; the token never leaves the server.
"""

from __future__ import annotations

import datetime as dt
import html
import logging
import os
import re
import uuid

import httpx
from sqlalchemy import Column, DateTime, String

from models.database import Base, SessionLocal
from services import features

logger = logging.getLogger(__name__)
# httpx logs every request's address at INFO, and a bot's address holds its token (as Wikipedia's holds the question).
logging.getLogger("httpx").setLevel(logging.WARNING)

API = "https://api.telegram.org"
MAX_MESSAGE = 4000            # Telegram's limit is 4096 characters after entities are parsed
MAX_DOWNLOAD = 20 * 1024 * 1024   # bots can't download larger files through getFile
TOP_K = 5
NOT_FOUND = "I couldn't find that in your documents."


def token() -> str:
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def secret() -> str:
    return os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()


def bot_username() -> str:
    return os.getenv("TELEGRAM_BOT_USERNAME", "").strip().lstrip("@")


features.register("telegram", default=True)     # also needs TELEGRAM_BOT_TOKEN and TELEGRAM_BOT_USERNAME


def enabled() -> bool:
    return bool(token() and bot_username()) and features.enabled("telegram")


class TelegramLink(Base):
    __tablename__ = "telegram_links"
    chat_id = Column(String, primary_key=True)
    client_id = Column(String, nullable=False, index=True)
    linked_at = Column(DateTime, nullable=False)


# ---------------------------------------------------------------------------------------------- links

def link_url(client_id: str) -> dict:
    """A one-time deep link that links the Telegram chat which opens it to this library."""
    from services import pairing

    code, ttl = pairing.start(client_id)
    return {"url": f"https://t.me/{bot_username()}?start={code.replace('-', '')}", "expires_in": ttl, "bot": bot_username()}


def link(chat_id: str, client_id: str) -> None:
    db = SessionLocal()
    try:
        row = db.get(TelegramLink, chat_id)
        if row:
            row.client_id, row.linked_at = client_id, dt.datetime.now(dt.timezone.utc)
        else:
            db.add(TelegramLink(chat_id=chat_id, client_id=client_id, linked_at=dt.datetime.now(dt.timezone.utc)))
        db.commit()
    finally:
        db.close()


def client_for(chat_id: str) -> str | None:
    db = SessionLocal()
    try:
        row = db.get(TelegramLink, chat_id)
        return row.client_id if row else None
    finally:
        db.close()


def unlink_chat(chat_id: str) -> bool:
    db = SessionLocal()
    try:
        n = db.query(TelegramLink).filter(TelegramLink.chat_id == chat_id).delete()
        db.commit()
        return bool(n)
    finally:
        db.close()


def unlink_client(client_id: str) -> int:
    db = SessionLocal()
    try:
        n = db.query(TelegramLink).filter(TelegramLink.client_id == client_id).delete()
        db.commit()
        return n
    finally:
        db.close()


def linked_count(client_id: str) -> int:
    db = SessionLocal()
    try:
        return db.query(TelegramLink).filter(TelegramLink.client_id == client_id).count()
    finally:
        db.close()


# ---------------------------------------------------------------------------------------------- Bot API

def api(method: str, **params) -> dict:
    """One Bot API call; {} on failure (a failed reply must not fail the webhook, or Telegram retries it)."""
    try:
        r = httpx.post(f"{API}/bot{token()}/{method}", json=params, timeout=30)
        data = r.json()
    except (httpx.HTTPError, ValueError) as e:
        logger.warning("telegram %s failed: %s", method, type(e).__name__)
        return {}
    if not data.get("ok"):
        logger.warning("telegram %s refused: %s", method, data.get("description"))
        return {}
    return data.get("result") or {}


def download(file_id: str, limit: int = MAX_DOWNLOAD) -> bytes | None:
    info = api("getFile", file_id=file_id)
    path = info.get("file_path")
    if not path or (info.get("file_size") or 0) > limit:
        return None
    try:
        r = httpx.get(f"{API}/file/bot{token()}/{path}", timeout=60)
        r.raise_for_status()
    except httpx.HTTPError as e:
        logger.warning("telegram download failed: %s", type(e).__name__)
        return None
    return r.content if len(r.content) <= limit else None


def send(chat_id: str, text: str) -> None:
    for part in split(text):
        api("sendMessage", chat_id=chat_id, text=part, parse_mode="HTML", link_preview_options={"is_disabled": True})


def typing(chat_id: str) -> None:
    api("sendChatAction", chat_id=chat_id, action="typing")


# ---------------------------------------------------------------------------------------------- formatting

def to_html(markdown: str) -> str:
    """The answer's light markdown as Telegram HTML: escaped first, then bold, italics, code and headings."""
    s = html.escape(markdown.strip(), quote=False)
    s = re.sub(r"^#{1,6}\s*(.+)$", r"<b>\1</b>", s, flags=re.M)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", s)
    s = re.sub(r"^\s*[-*]\s+", "• ", s, flags=re.M)
    return s


def split(text: str, size: int = MAX_MESSAGE) -> list[str]:
    """Messages under Telegram's limit, cut at paragraph or line breaks, never inside a tag."""
    parts, rest = [], text
    while len(rest) > size:
        cut = max(rest.rfind("\n\n", 0, size), rest.rfind("\n", 0, size))
        if cut <= 0:
            cut = rest.rfind(" ", 0, size)
        if cut <= 0:
            cut = size
        if rest.rfind("<", 0, cut) > rest.rfind(">", 0, cut):     # don't split an open tag
            cut = rest.rfind("<", 0, cut)
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest.strip():
        parts.append(rest)
    return parts or [""]


def sources_footer(chunks: list[dict], answer: str) -> str:
    """
    The cited passages, numbered as the answer cites them. An answer without [n] markers gets each searched
    document page once, unnumbered (numbers nothing refers to would only confuse).
    """
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    name = lambda c: f"{html.escape(c.get('doc_name') or 'document')}, p. {c.get('page', '?')}"  # noqa: E731
    if cited:
        lines = [f"[{i}] {name(c)}" for i, c in enumerate(chunks, 1) if i in cited]
    else:
        lines = [f"• {n}" for n in dict.fromkeys(name(c) for c in chunks)]
    return "\n\n<b>Sources</b>\n" + "\n".join(lines) if lines else ""


# ---------------------------------------------------------------------------------------------- answering

MAX_DOCS = 30


def _ready_docs(client_id: str) -> list:
    from models.database import Document
    from services.demo import visible_to

    db = SessionLocal()
    try:
        q = db.query(Document).filter(Document.status == "indexed").order_by(Document.upload_date.desc())
        # the samples are for a newcomer; once someone has a document of their own, they stay out of its answers
        return q.filter(Document.client_id == client_id).limit(MAX_DOCS).all() or q.filter(visible_to(client_id)).limit(MAX_DOCS).all()
    finally:
        db.close()


def answer(client_id: str, question: str) -> str:
    """A cited answer over the library as Telegram HTML, or a plain explanation of why there isn't one."""
    from fastapi import HTTPException

    from services import citations, date_passages, library_search, web_lookup
    from services.injection import guard_output
    from services.limits import check_and_count
    from services.llm import build_messages
    from services.llm_router import AllProvidersFailed, complete

    docs = _ready_docs(client_id)
    if not docs:
        return "Your library has no indexed documents yet. Send me a PDF, DOCX or TXT and ask once it's ready."
    try:
        check_and_count("answer", client_id, None)
    except HTTPException as e:
        return html.escape(str(e.detail))
    found = library_search.gather(docs, question, top_k=TOP_K)
    chunks = found.chunks
    if not chunks:
        return NOT_FOUND
    asked = question + (date_passages.note(question) if found.dated else "")
    messages, fence = build_messages(asked, chunks, "balanced")
    try:
        raw, _ = complete("answer", messages, temperature=0.2, max_tokens=1200)
    except AllProvidersFailed:
        return "Every free model is busy right now. Try again in a few minutes."
    report = guard_output(citations.normalise(raw, len(chunks)), chunks, fence)
    if report.get("leaked"):
        return "I couldn't answer that safely from these documents."
    if web_lookup.found_nothing(question, report["text"]):
        return NOT_FOUND
    return to_html(report["text"]) + sources_footer(chunks, report["text"])


def add_document(client_id: str, filename: str, data: bytes, image: bool = False) -> str:
    """Saves a file sent to the bot into the library and queues it like an upload. Returns a reply."""
    from fastapi import HTTPException

    from config import UPLOAD_DIR
    from models.database import Document
    from routers.documents import MAX_FILE_MB, MAX_LIBRARY_MB
    from services import features, image_docs, queue, safe_parse
    from services.limits import check_and_count

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if image:
        if not features.enabled("image_docs"):
            return "Pictures aren't accepted right now. Send a PDF, DOCX or TXT."
    elif ext not in {"pdf", "docx", "txt"} and not (ext in image_docs.IMAGE_TYPES and features.enabled("image_docs")):
        return "I can add PDF, DOCX and TXT files (and pictures). That one isn't supported."
    image = image or ext in image_docs.IMAGE_TYPES
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        return f"That file is larger than {MAX_FILE_MB} MB."
    db = SessionLocal()
    try:
        used = sum(d.file_size or 0 for d in db.query(Document).filter(Document.client_id == client_id).all())
        if used + len(data) > MAX_LIBRARY_MB * 1024 * 1024:
            return f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document in the web app to make room."
        db.commit()
        try:
            check_and_count("upload", client_id, None)
        except HTTPException as e:
            return html.escape(str(e.detail))
        doc_id = str(uuid.uuid4())
        save_path = os.path.join(UPLOAD_DIR, f"{doc_id}.{ext}")
        with open(save_path, "wb") as f:
            f.write(data)
        if image:
            pdf_path = os.path.join(UPLOAD_DIR, f"{doc_id}.pdf")
            try:
                image_docs.convert_upload(save_path, pdf_path)
            except safe_parse.FileRefused as e:
                return html.escape(str(e))
            save_path, ext = pdf_path, "pdf"
        db.add(Document(id=doc_id, filename=filename, file_type=ext, file_size=os.path.getsize(save_path),
                        status="processing", client_id=client_id, origin="image" if image else "telegram"))
        db.commit()
    finally:
        db.close()
    queue.enqueue("ingest", doc_id, client_id=client_id, priority=queue.PRIORITY_UPLOAD,
                  payload={"path": save_path, "ext": ext})
    return f"Added <b>{html.escape(filename)}</b> to your library. Ask about it in a minute, once it's indexed."


HELP = (
    "<b>DocuMind</b> answers from your own documents, with citations.\n\n"
    "• Ask a question in a message or a voice note\n"
    "• Send a PDF, DOCX, TXT or a photo to add it to your library\n"
    "• /docs lists your documents\n"
    "• /unlink disconnects this chat"
)
NOT_LINKED = ("This chat isn't linked to a DocuMind library yet. Open DocuMind, go to <b>Settings → Telegram</b> "
              "and tap <b>Connect Telegram</b>.")


def handle(update: dict) -> None:
    """One update from Telegram: replies are sent here; nothing is returned."""
    msg = update.get("message") or {}
    chat = msg.get("chat") or {}
    if not chat or chat.get("type") != "private":
        return                                            # groups and channels aren't supported (privacy)
    chat_id = str(chat["id"])
    text = (msg.get("text") or "").strip()

    if text.startswith("/start"):
        from fastapi import HTTPException

        from services import limits, pairing

        code = text[len("/start"):].strip()
        if not code:
            send(chat_id, HELP if client_for(chat_id) else NOT_LINKED)
            return
        if limits.enabled():                          # guessing codes: a few tries a minute per chat
            try:
                limits._check_burst("pair", [("ip", f"telegram:{chat_id}")])
            except HTTPException:
                send(chat_id, "Too many tries. Wait a minute, then open a new link from Settings → Telegram.")
                return
        cid = pairing.claim(code)
        if not cid:
            send(chat_id, "That link has expired or was already used. Make a new one in Settings → Telegram.")
            return
        link(chat_id, cid)
        send(chat_id, "Linked to your DocuMind library.\n\n" + HELP)
        return
    if text in {"/help", "/help@" + bot_username()}:
        send(chat_id, HELP)
        return

    cid = client_for(chat_id)
    if not cid:
        send(chat_id, NOT_LINKED)
        return
    if text.startswith("/unlink"):
        unlink_chat(chat_id)
        send(chat_id, "Disconnected. Your documents stay in DocuMind; this chat can't reach them any more.")
        return
    if text.startswith("/docs"):
        docs = _ready_docs(cid)
        lines = [f"• {html.escape(d.filename)}" for d in docs[:30]]
        more = f"\n…and {len(docs) - 30} more" if len(docs) > 30 else ""
        send(chat_id, ("<b>Your documents</b>\n" + "\n".join(lines) + more) if docs else "Your library is empty.")
        return

    if msg.get("voice") or msg.get("audio"):
        from services import voice

        note = msg.get("voice") or msg.get("audio")
        typing(chat_id)
        audio = download(note["file_id"], limit=voice.MAX_BYTES)
        if not audio:
            send(chat_id, "That voice note is too long. Keep a question under a minute.")
            return
        try:
            heard = voice.transcribe(audio, "voice.ogg")["text"]
        except voice.VoiceError as e:
            send(chat_id, html.escape(str(e)))
            return
        if not heard:
            send(chat_id, "I couldn't make out a question in that voice note.")
            return
        send(chat_id, f"🎙 <i>{html.escape(heard)}</i>")
        typing(chat_id)
        send(chat_id, answer(cid, heard))
        return

    if msg.get("document") or msg.get("photo"):
        typing(chat_id)
        if msg.get("photo"):
            biggest = max(msg["photo"], key=lambda p: p.get("file_size") or p.get("width", 0) * p.get("height", 0))
            file_id, name, image = biggest["file_id"], f"Photo {dt.date.today().isoformat()}.jpg", True
        else:
            d = msg["document"]
            file_id, name, image = d["file_id"], d.get("file_name") or "document", False
        data = download(file_id)
        if data is None:
            send(chat_id, "I couldn't download that file (Telegram lets bots fetch files up to 20 MB).")
            return
        send(chat_id, add_document(cid, name, data, image=image))
        return

    if text and not text.startswith("/"):
        typing(chat_id)
        send(chat_id, answer(cid, text))
        return
    send(chat_id, HELP)


# ---------------------------------------------------------------------------------------------- setup

_seen: list[int] = []


def first_time(update_id: int | None) -> bool:
    """Telegram may deliver an update twice (a slow reply, a restart): each update id is handled once."""
    if update_id is None:
        return True
    if update_id in _seen:
        return False
    _seen.append(update_id)
    del _seen[:-500]
    return True


def set_webhook(base_url: str) -> dict:
    return api("setWebhook", url=base_url.rstrip("/") + "/api/telegram/webhook", secret_token=secret(),
               allowed_updates=["message"], drop_pending_updates=True)


def poll() -> None:
    """Long polling for local runs (no public URL); the webhook is removed first, as Telegram requires."""
    api("deleteWebhook")
    offset = None
    logger.info("telegram: polling as @%s", bot_username())
    while True:
        try:
            r = httpx.post(f"{API}/bot{token()}/getUpdates", json={"timeout": 50, "offset": offset,
                                                                    "allowed_updates": ["message"]}, timeout=60)
            updates = r.json().get("result") or []
        except (httpx.HTTPError, ValueError):
            continue
        for u in updates:
            offset = u["update_id"] + 1
            try:
                handle(u)
            except Exception:  # noqa: BLE001 — one bad update mustn't stop the bot
                logger.exception("telegram update failed")


if __name__ == "__main__":
    import sys

    import config  # noqa: F401 — loads .env

    logging.basicConfig(level=logging.INFO)
    if not token() or not bot_username():
        sys.exit("Set TELEGRAM_BOT_TOKEN and TELEGRAM_BOT_USERNAME first.")
    if sys.argv[1:2] == ["set-webhook"] and len(sys.argv) > 2:
        if not secret():
            sys.exit("Set TELEGRAM_WEBHOOK_SECRET first (any long random string).")
        print("webhook set" if set_webhook(sys.argv[2]) else "failed")
    elif sys.argv[1:2] == ["poll"]:
        poll()
    else:
        sys.exit(__doc__)
