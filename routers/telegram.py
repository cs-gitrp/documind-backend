"""
PRD 2.2: the Telegram bot (services/telegram.py).

POST   /api/telegram/webhook   Telegram's updates; X-Telegram-Bot-Api-Secret-Token must match TELEGRAM_WEBHOOK_SECRET.
                               Answered 200 at once and handled in the background, so a slow answer never makes
                               Telegram resend the update.
GET    /api/telegram/status    (X-Client-Id) {"enabled", "bot", "linked": chats linked to this library}
POST   /api/telegram/link      (X-Client-Id) {"url": t.me deep link, "expires_in", "bot"}
DELETE /api/telegram/link      (X-Client-Id) unlinks every chat linked to this library
"""

import hmac

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request

from services import telegram

router = APIRouter(prefix="/api/telegram", tags=["telegram"])


def _handle(update: dict) -> None:
    try:
        telegram.handle(update)
    except Exception:  # noqa: BLE001 — logged; Telegram already has its 200
        telegram.logger.exception("telegram update failed")


@router.post("/webhook")
async def webhook(request: Request, background: BackgroundTasks,
                  x_telegram_bot_api_secret_token: str | None = Header(None)):
    if not telegram.enabled() or not telegram.secret():
        raise HTTPException(404, "Not found")
    if not hmac.compare_digest((x_telegram_bot_api_secret_token or "").encode(), telegram.secret().encode()):
        raise HTTPException(403, "Forbidden")
    try:
        update = await request.json()
    except ValueError:
        raise HTTPException(400, "Bad update") from None
    if isinstance(update, dict) and telegram.first_time(update.get("update_id")):
        background.add_task(_handle, update)
    return {"ok": True}


@router.get("/status")
def status(x_client_id: str | None = Header(None)):
    on = telegram.enabled()
    return {"enabled": on, "bot": telegram.bot_username() if on else None,
            "linked": telegram.linked_count(x_client_id) if on and x_client_id else 0}


@router.post("/link")
def make_link(x_client_id: str | None = Header(None)):
    if not telegram.enabled():
        raise HTTPException(404, "The Telegram bot isn't set up on this server.")
    if not x_client_id:
        raise HTTPException(400, "This browser has no DocuMind id yet; reload the app.")
    return telegram.link_url(x_client_id)


@router.delete("/link")
def remove_links(x_client_id: str | None = Header(None)):
    if not x_client_id:
        raise HTTPException(400, "This browser has no DocuMind id yet; reload the app.")
    return {"unlinked": telegram.unlink_client(x_client_id)}
