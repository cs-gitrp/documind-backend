"""
Google Calendar: add an action item's deadline or meeting as an event (only from the person's Approve on a preview),
and read events when a question is about meetings or dates.

Google has no hosted MCP server for Calendar, so this talks to the Calendar REST API (v3) directly, on the person's
primary calendar, with the calendar.events scope only. Tokens are the same encrypted connector link as every app,
refreshed shortly before they expire or once after a 401.
"""

from __future__ import annotations

import datetime as dt
import re

import httpx

from services.connectors import mcp_client, store

API = "https://www.googleapis.com/calendar/v3"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)
READ, CREATE = "events", "create"


def _request(owner: str, method: str, path: str, **kw) -> dict:
    """One Calendar API call for this owner; refreshes the sign-in once if Google says it has expired."""
    link_id, tokens = mcp_client._tokens(owner, "calendar", "")
    for attempt in (0, 1):
        try:
            with httpx.Client(timeout=TIMEOUT) as http:
                r = http.request(method, f"{API}{path}", headers={"Authorization": f"Bearer {tokens['access_token']}"}, **kw)
        except httpx.HTTPError as e:
            raise mcp_client.ConnectorError("Google Calendar couldn't be reached. Try again in a minute.") from e
        if r.status_code == 401 and attempt == 0:
            tokens = mcp_client._refresh(link_id, "calendar", tokens, "")
            continue
        break
    if r.status_code == 401:
        store.update_tokens(link_id, None, status="expired")
        raise mcp_client.NotConnected("The connection to Google Calendar expired. Connect again.")
    if r.status_code == 403:
        raise mcp_client.ConnectorError("Google Calendar refused: check that the Calendar API is enabled and access was allowed.")
    if r.status_code >= 400:
        try:
            msg = (r.json().get("error") or {}).get("message", "")
        except ValueError:
            msg = ""
        raise mcp_client.ConnectorError(f"Google Calendar refused: {msg[:160] or f'error {r.status_code}'}")
    store.update_tokens(link_id, None, used=True)
    return r.json() if r.content else {}


def label_for(access_token: str) -> str | None:
    """The account's name for the connection card: the main calendar's name, which is the Google account's email.
    (The events list carries it; the calendar resource itself needs more than the events scope.)"""
    try:
        with httpx.Client(timeout=TIMEOUT) as http:
            r = http.get(f"{API}/calendars/primary/events", params={"maxResults": 1},
                         headers={"Authorization": f"Bearer {access_token}"})
        return r.json().get("summary") if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        return None


def info(owner: str) -> dict:
    d = _request(owner, "GET", "/calendars/primary/events", params={"maxResults": 1})
    return {"calendar": d.get("summary") or d.get("id") or "Your calendar", "timezone": d.get("timeZone") or "UTC"}


def _end_time(date: str, start: str, minutes: int) -> tuple[str, str]:
    t = dt.datetime.strptime(f"{date} {start}", "%Y-%m-%d %H:%M")
    e = t + dt.timedelta(minutes=minutes)
    return t.strftime("%Y-%m-%dT%H:%M:00"), e.strftime("%Y-%m-%dT%H:%M:00")


def create_event(owner: str, title: str, description: str, date: str, start: str | None = None, minutes: int = 30,
                 timezone: str | None = None) -> dict:
    """An event on the primary calendar: all-day on `date`, or from `start` (HH:MM) for `minutes` in `timezone`."""
    body: dict = {"summary": title[:250], "description": description[:8000]}
    if start:
        tz = timezone or info(owner)["timezone"]
        s, e = _end_time(date, start, minutes)
        body["start"], body["end"] = {"dateTime": s, "timeZone": tz}, {"dateTime": e, "timeZone": tz}
    else:
        nxt = (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()
        body["start"], body["end"] = {"date": date}, {"date": nxt}
    d = _request(owner, "POST", "/calendars/primary/events", json=body)
    return {"id": d.get("id"), "url": d.get("htmlLink"), "title": d.get("summary") or title}


def _when(ev: dict) -> str:
    s, e = ev.get("start") or {}, ev.get("end") or {}
    if s.get("date"):
        return f"all day on {s['date']}"
    try:
        a = dt.datetime.fromisoformat(s["dateTime"])
        b = dt.datetime.fromisoformat(e["dateTime"]) if e.get("dateTime") else None
        return a.strftime("%a %d %b %Y, %H:%M") + (b.strftime("–%H:%M") if b else "") + (f" ({s['timeZone']})" if s.get("timeZone") else "")
    except (KeyError, ValueError):
        return ""


def search(owner: str, words: str, limit: int = 8) -> list[dict]:
    """Events matching the key words, from six months back to a year ahead, soonest first."""
    now = dt.datetime.now(dt.timezone.utc)
    params = {"q": words, "singleEvents": "true", "orderBy": "startTime", "maxResults": limit,
              "timeMin": (now - dt.timedelta(days=180)).isoformat(), "timeMax": (now + dt.timedelta(days=365)).isoformat()}
    items = _request(owner, "GET", "/calendars/primary/events", params=params).get("items") or []
    out = []
    for ev in items:
        if not isinstance(ev, dict) or ev.get("status") == "cancelled":
            continue
        desc = " ".join(re.sub(r"<[^>]+>", " ", ev.get("description") or "").split())
        parts = [f"{ev.get('summary') or 'Untitled event'}.", f"When: {_when(ev)}." if _when(ev) else "",
                 f"Where: {ev['location']}." if ev.get("location") else "", desc]
        out.append({"title": ev.get("summary") or "Untitled event", "url": ev.get("htmlLink") or "",
                    "text": " ".join(p for p in parts if p)[:4000]})
    return out
