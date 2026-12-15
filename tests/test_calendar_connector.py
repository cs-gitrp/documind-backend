"""Google Calendar connector: sign-in with DocuMind's own Google client (offline access, events scope, PKCE, no
self-registration), events created only through the approve endpoint and its rule, a 401 refreshed once, and events
found while answering."""

import json
import os
import uuid
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_AUTH_SECRET", "test-secret-" + "x" * 40)
os.environ.setdefault("CORS_ORIGINS", "http://localhost:3100")

from main import app  # noqa: E402
from models.database import init_db  # noqa: E402
from services.connectors import apps_search, calendar, oauth, store  # noqa: E402

init_db()
client = TestClient(app)
WEB = "http://localhost:3100/connectors"


class FakeGoogle:
    """Google's token endpoint and the Calendar API, in one mock transport."""

    def __init__(self):
        self.token_forms: list[dict] = []
        self.events: list[dict] = []
        self.expire_next = False
        self.n = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith("https://oauth2.googleapis.com/token"):
            form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
            self.token_forms.append(form)
            self.n += 1
            body = {"access_token": f"g-at-{self.n}", "expires_in": 3600}
            if form["grant_type"] == "authorization_code":
                body["refresh_token"] = "g-rt"
            return httpx.Response(200, json=body)
        if url.startswith(calendar.API):
            if self.expire_next:
                self.expire_next = False
                return httpx.Response(401, json={"error": {"message": "Invalid Credentials"}})
            path = request.url.path
            if path.endswith("/calendars/primary"):           # needs more than the events scope, like real Google
                return httpx.Response(403, json={"error": {"message": "Insufficient Permission"}})
            if path.endswith("/calendars/primary/events") and request.url.params.get("maxResults") == "1":
                return httpx.Response(200, json={"summary": "me@example.com", "timeZone": "Asia/Kolkata", "items": []})
            if path.endswith("/calendars/primary/events") and request.method == "POST":
                ev = json.loads(request.content)
                ev["id"], ev["htmlLink"] = f"ev{len(self.events)}", f"https://calendar.google.com/event?eid=ev{len(self.events)}"
                self.events.append(ev)
                return httpx.Response(200, json=ev)
            if path.endswith("/calendars/primary/events") and request.method == "GET":
                q = request.url.params.get("q", "").lower()
                hits = [{"summary": "Budget review with finance", "htmlLink": "https://calendar.google.com/event?eid=b1",
                         "start": {"dateTime": "2026-12-15T10:00:00+05:30", "timeZone": "Asia/Kolkata"},
                         "end": {"dateTime": "2026-12-15T11:00:00+05:30"}, "location": "Room 4",
                         "description": "Go through the <b>Q1 budget</b> numbers"}]
                return httpx.Response(200, json={"items": [h for h in hits if all(w in h["summary"].lower() + " budget" for w in q.split())]})
        return httpx.Response(404)


@pytest.fixture()
def google(monkeypatch):
    fake = FakeGoogle()
    transport = httpx.MockTransport(fake.handler)
    real = httpx.Client
    monkeypatch.setattr(oauth, "_client", lambda: real(transport=transport))
    monkeypatch.setattr(calendar.httpx, "Client", lambda **kw: real(transport=transport, **kw))
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "docu-client.apps.googleusercontent.com")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "docu-secret")
    return fake


def _connect(owner: str) -> dict:
    r = client.post("/api/connectors/calendar/connect", json={"return_to": WEB}, headers={"X-Client-Id": owner})
    assert r.status_code == 200, r.text
    url = urlsplit(r.json()["url"])
    q = {k: v[0] for k, v in parse_qs(url.query).items()}
    back = client.get("/api/connectors/calendar/callback", params={"code": "g-code", "state": q["state"]}, follow_redirects=False)
    assert back.status_code == 303 and "connected=1" in back.headers["location"]
    return {"host": url.netloc, **q}


def test_signing_in_uses_documinds_google_client_with_offline_access(google):
    owner = f"cal-{uuid.uuid4().hex[:8]}"
    q = _connect(owner)
    assert q["host"] == "accounts.google.com"
    assert q["client_id"] == "docu-client.apps.googleusercontent.com"
    assert q["scope"] == "https://www.googleapis.com/auth/calendar.events"
    assert q["access_type"] == "offline" and q["code_challenge_method"] == "S256" and "resource" not in q
    form = google.token_forms[-1]
    assert form["client_secret"] == "docu-secret" and form["code_verifier"] and "resource" not in form
    link = store.get_link(owner, "calendar")
    assert link.status == "connected" and link.label == "me@example.com"
    assert "g-rt" not in (link.secret or "")                       # stored encrypted
    tools = {t["id"]: t["mode"] for t in client.get("/api/connectors/calendar/tools", headers={"X-Client-Id": owner}).json()["tools"]}
    assert tools == {"events": "on", "create": "ask"}


def test_without_google_keys_it_cannot_start(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLIENT_ID", raising=False)
    r = client.post("/api/connectors/calendar/connect", json={"return_to": WEB}, headers={"X-Client-Id": "cal-nokeys"})
    assert r.status_code == 502 and "isn't set up" in r.json()["detail"]


def test_events_are_added_all_day_or_timed_and_the_rule_can_stop_it(google):
    owner = f"cal-{uuid.uuid4().hex[:8]}"
    _connect(owner)
    h = {"X-Client-Id": owner}
    r = client.post("/api/connectors/calendar/events", json={"title": "Submit report", "date": "2026-12-31"}, headers=h)
    assert r.status_code == 200 and r.json()["url"].startswith("https://calendar.google.com/")
    assert google.events[-1]["start"] == {"date": "2026-12-31"} and google.events[-1]["end"] == {"date": "2027-01-01"}
    r = client.post("/api/connectors/calendar/events", json={"title": "Review", "date": "2026-12-15", "start": "23:45",
                                                             "minutes": 30, "timezone": "Asia/Kolkata"}, headers=h)
    assert r.status_code == 200
    assert google.events[-1]["start"] == {"dateTime": "2026-12-15T23:45:00", "timeZone": "Asia/Kolkata"}
    assert google.events[-1]["end"] == {"dateTime": "2026-12-16T00:15:00", "timeZone": "Asia/Kolkata"}
    assert client.post("/api/connectors/calendar/events", json={"title": "x", "date": "31-12-2026"}, headers=h).status_code == 422
    assert client.put("/api/connectors/calendar/rules", json={"tool": "create", "mode": "on"}, headers=h).status_code == 400
    assert client.put("/api/connectors/calendar/rules", json={"tool": "create", "mode": "off"}, headers=h).status_code == 200
    r = client.post("/api/connectors/calendar/events", json={"title": "Blocked", "date": "2026-12-31"}, headers=h)
    assert r.status_code == 403 and len(google.events) == 2
    acts = [a["summary"] for a in client.get("/api/connectors/calendar/activity", headers=h).json()["activity"]]
    assert any("Submit report" in a and "approved" in a for a in acts)


def test_an_expired_token_is_refreshed_once(google):
    owner = f"cal-{uuid.uuid4().hex[:8]}"
    _connect(owner)
    google.expire_next = True
    assert calendar.info(owner)["timezone"] == "Asia/Kolkata"
    assert google.token_forms[-1]["grant_type"] == "refresh_token" and google.token_forms[-1]["refresh_token"] == "g-rt"


def test_events_are_found_while_answering(google):
    owner = f"cal-{uuid.uuid4().hex[:8]}"
    _connect(owner)
    assert "calendar" in apps_search.ready_apps(owner)
    assert apps_search.mentions_app("when is the budget meeting?")
    pages = apps_search._calendar(owner, apps_search.keywords("When is the budget review meeting?"))
    assert pages and pages[0].provider == "calendar" and pages[0].site == "Google Calendar"
    assert "Room 4" in pages[0].text and "Q1 budget" in pages[0].text and "<b>" not in pages[0].text
    client.put("/api/connectors/calendar/rules", json={"tool": "events", "mode": "off"}, headers={"X-Client-Id": owner})
    assert "calendar" not in apps_search.ready_apps(owner)


def test_is_calendar_connected_gets_a_direct_answer(google):
    from services.connectors import assistant

    owner = f"cal-{uuid.uuid4().hex[:8]}"
    assert "isn't connected yet" in assistant.status_reply(owner, "is calender connected?")
    _connect(owner)
    reply = assistant.status_reply(owner, "is calender connected?")
    assert reply.startswith("Yes, **Google Calendar** (me@example.com) is connected.") and "after you approve" in reply
    every = assistant.status_reply(owner, "which apps are connected?")
    assert "Notion" in every and "Linear" in every and "Yes, **Google Calendar**" in every
    assert assistant.status_reply(owner, "what does the calendar say about friday?") is None
    assert assistant.is_status_question("what are my connections?")
