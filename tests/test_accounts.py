"""A1 optional sign-in: tokens, the owner swap, claim, device links (extension, MCP) and account deletion."""

import os
import time
import uuid

import jwt
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_AUTH_SECRET", "test-secret-" + "x" * 40)

from main import app  # noqa: E402
from models.database import (  # noqa: E402
    ChatSession,
    DocArtifact,
    Document,
    Feedback,
    Message,
    SessionLocal,
    ShareLink,
    init_db,
)
from services import accounts  # noqa: E402
from services.demo import DEMO_CLIENT  # noqa: E402

init_db()
client = TestClient(app)


@pytest.fixture(autouse=True)
def _secret(monkeypatch):
    monkeypatch.setenv("API_AUTH_SECRET", "test-secret-" + "x" * 40)
    accounts._seen.clear()


def signed_in(sub: str, device: str | None = None) -> dict:
    h = {"Authorization": f"Bearer {accounts.mint_token(sub)}"}
    if device:
        h["X-Client-Id"] = device
    return h


def _add_doc(owner: str, name: str = "notes.txt") -> str:
    db = SessionLocal()
    try:
        doc = Document(id=str(uuid.uuid4()), filename=name, file_type="txt", file_size=10, status="ready", client_id=owner)
        db.add(doc)
        db.commit()
        return doc.id
    finally:
        db.close()


def _add_chat(owner: str, doc_id: str) -> tuple[str, str]:
    db = SessionLocal()
    try:
        s = ChatSession(id=str(uuid.uuid4()), title="t", document_id=doc_id, client_id=owner)
        m = Message(id=str(uuid.uuid4()), session_id=s.id, role="assistant", content="a")
        db.add_all([s, m, Feedback(message_id=m.id, session_id=s.id, client_id=owner, rating=1),
                    ShareLink(id=uuid.uuid4().hex, session_id=s.id, client_id=owner)])
        db.commit()
        return s.id, m.id
    finally:
        db.close()


def _names(headers: dict) -> set[str]:
    return {d["filename"] for d in client.get("/api/documents/", headers=headers).json() if not d.get("demo")}


# ── Tokens and the owner swap ──

def test_a_signed_in_request_acts_for_the_account_not_the_browser():
    device = str(uuid.uuid4())
    _add_doc(device, "anon.txt")
    _add_doc(accounts.account_key("github:42"), "mine.txt")
    assert _names({"X-Client-Id": device}) == {"anon.txt"}
    assert _names(signed_in("github:42", device)) == {"mine.txt"}


def test_bad_tokens_are_refused_with_a_readable_reason():
    sub, now = "google:7", int(time.time())
    base = {"iss": accounts.ISSUER, "aud": accounts.AUDIENCE, "sub": sub, "iat": now, "exp": now + 600}
    secret = os.environ["API_AUTH_SECRET"]
    cases = {
        "expired": jwt.encode({**base, "iat": now - 4000, "exp": now - 3000}, secret, algorithm="HS256"),
        "wrong secret": jwt.encode(base, "another-secret-" + "y" * 40, algorithm="HS256"),
        "wrong audience": jwt.encode({**base, "aud": "someone-else"}, secret, algorithm="HS256"),
        "too long-lived": jwt.encode({**base, "exp": now + 86400}, secret, algorithm="HS256"),
        "bad subject": jwt.encode({**base, "sub": "facebook:1"}, secret, algorithm="HS256"),
        "alg none": jwt.encode(base, None, algorithm="none"),
        "garbage": "not-a-token",
    }
    for why, token in cases.items():
        r = client.get("/api/documents/", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 401, why
        assert "sign" in r.json()["detail"].lower(), why


def test_an_account_key_or_the_demo_owner_cannot_be_sent_as_a_client_id():
    key = accounts.account_key("github:1001")
    doc = _add_doc(key, "secret.txt")
    for cid in (key, DEMO_CLIENT):
        r = client.get("/api/documents/", headers={"X-Client-Id": cid})
        assert r.status_code == 401
    assert client.delete(f"/api/documents/{doc}", headers={"X-Client-Id": key}).status_code == 401
    demo_like = _add_doc(DEMO_CLIENT, "demo-guard.txt")
    assert client.delete(f"/api/documents/{demo_like}", headers={"X-Client-Id": DEMO_CLIENT}).status_code == 401


def test_without_the_shared_secret_sign_in_is_off(monkeypatch):
    monkeypatch.setenv("API_AUTH_SECRET", "")
    assert client.get("/api/features").json()["features"]["accounts"] is False
    r = client.get("/api/documents/", headers={"Authorization": "Bearer x.y.z"})
    assert r.status_code == 401 and "isn't set up" in r.json()["detail"]
    monkeypatch.setenv("API_AUTH_SECRET", "test-secret-" + "x" * 40)
    assert client.get("/api/features").json()["features"]["accounts"] is True


def test_anonymous_use_is_unchanged():
    device = str(uuid.uuid4())
    _add_doc(device, "plain.txt")
    assert _names({"X-Client-Id": device}) == {"plain.txt"}
    assert client.get("/api/account", headers={"X-Client-Id": device}).json()["signed_in"] is False


def test_the_user_row_keeps_a_hash_never_the_email():
    eh = "a" * 64
    token = accounts.mint_token("google:555", email_hash=eh)
    r = client.get("/api/account", headers={"Authorization": f"Bearer {token}"}).json()
    assert r["signed_in"] and r["provider"] == "google"
    db = SessionLocal()
    try:
        row = db.get(accounts.User, accounts.account_key("google:555"))
        assert row.email_hash == eh and not hasattr(row, "email")
    finally:
        db.close()


# ── Claim ──

def test_claim_moves_everything_this_browser_made_into_the_account():
    device, sub = str(uuid.uuid4()), f"github:{uuid.uuid4().int % 10**8}"
    key = accounts.account_key(sub)
    doc = _add_doc(device, "draft.txt")
    session, _ = _add_chat(device, doc)
    r = client.post("/api/account/claim", headers=signed_in(sub, device)).json()
    assert r["moved"]["documents"] == 1 and r["moved"]["chat_sessions"] == 1
    assert r["moved"]["feedback"] == 1 and r["moved"]["share_links"] == 1
    assert _names({"X-Client-Id": device}) == set()                         # the browser's own library is empty
    assert _names(signed_in(sub)) == {"draft.txt"}                          # any device signed in sees it
    sessions = client.get("/api/chat/sessions", headers=signed_in(sub)).json()
    assert [s["id"] for s in sessions] == [session]
    again = client.post("/api/account/claim", headers=signed_in(sub, device)).json()
    assert not any(again["moved"].values())                                  # nothing left: harmless
    other_device = str(uuid.uuid4())
    _add_doc(other_device, "laptop.txt")
    client.post("/api/account/claim", headers=signed_in(sub, other_device))
    assert _names(signed_in(sub)) == {"draft.txt", "laptop.txt"}
    assert key.startswith("acct_")


def test_claim_needs_a_sign_in_and_never_takes_reserved_owners():
    device = str(uuid.uuid4())
    assert client.post("/api/account/claim", headers={"X-Client-Id": device}).status_code == 401
    victim = accounts.account_key("google:victim")
    _add_doc(victim, "victim.txt")
    demo_before = _names_demo()
    for reserved in (DEMO_CLIENT, victim, "dvl_whatever"):
        moved = accounts.claim_device(accounts.account_key("github:thief"), reserved)
        assert not any(moved.values())
    assert _names(signed_in("google:victim")) == {"victim.txt"}
    assert _names_demo() == demo_before


def _names_demo() -> int:
    db = SessionLocal()
    try:
        return db.query(Document).filter(Document.client_id == DEMO_CLIENT).count()
    finally:
        db.close()


def test_a_vote_the_account_already_has_wins_over_the_browsers():
    sub, device = "github:vote", str(uuid.uuid4())
    key = accounts.account_key(sub)
    doc = _add_doc(device)
    session, message = _add_chat(device, doc)
    db = SessionLocal()
    try:
        db.add(Feedback(message_id=message, session_id=session, client_id=key, rating=-1))
        db.commit()
    finally:
        db.close()
    client.post("/api/account/claim", headers=signed_in(sub, device))
    db = SessionLocal()
    try:
        votes = db.query(Feedback).filter(Feedback.message_id == message).all()
        assert [(v.client_id, v.rating) for v in votes] == [(key, -1)]
    finally:
        db.close()


# ── Device links: extension pairing and MCP ──

def test_pairing_while_signed_in_gives_the_extension_a_revocable_device_key():
    sub = f"google:{uuid.uuid4().int % 10**8}"
    _add_doc(accounts.account_key(sub), "synced.txt")
    code = client.post("/api/pair/start", headers=signed_in(sub, str(uuid.uuid4()))).json()["code"]
    got = client.post("/api/pair/claim", json={"code": code}).json()["client_id"]
    assert got.startswith("dvl_")                                             # not the account key
    assert _names({"X-Client-Id": got}) == {"synced.txt"}                     # same library as the web app
    links = client.get("/api/account/links", headers=signed_in(sub)).json()["links"]
    assert [link["label"] for link in links] == ["extension"]
    assert client.delete(f"/api/account/links/{links[0]['id']}", headers=signed_in(sub)).json()["success"]
    r = client.get("/api/documents/", headers={"X-Client-Id": got})
    assert r.status_code == 401 and "Pair it again" in r.json()["detail"]


def test_an_unlinked_extension_can_pair_again_whatever_id_it_still_sends():
    device = str(uuid.uuid4())
    code = client.post("/api/pair/start", headers={"X-Client-Id": device}).json()["code"]
    r = client.post("/api/pair/claim", json={"code": code}, headers={"X-Client-Id": "dvl_revoked-long-ago"})
    assert r.status_code == 200 and r.json() == {"client_id": device}
    fresh = client.post("/api/pair/claim", json={"code": "ABCD-EFGH"}, headers={"X-Client-Id": str(uuid.uuid4())})
    assert fresh.status_code == 404                                         # an unknown fresh id is fine too


def test_anonymous_pairing_still_hands_over_the_browser_id():
    device = str(uuid.uuid4())
    code = client.post("/api/pair/start", headers={"X-Client-Id": device}).json()["code"]
    assert client.post("/api/pair/claim", json={"code": code}).json() == {"client_id": device}


def test_links_are_per_account_and_capped():
    a, b = "github:link-a", "github:link-b"
    made = client.post("/api/account/links", json={"label": "assistant"}, headers=signed_in(a)).json()
    assert made["key"].startswith("dvl_") and made["label"] == "assistant"
    assert client.delete(f"/api/account/links/{made['id']}", headers=signed_in(b)).status_code == 404
    assert client.post("/api/account/links", json={"label": "assistant"},
                       headers={"X-Client-Id": str(uuid.uuid4())}).status_code == 401
    for _ in range(accounts.MAX_LINKS + 3):
        client.post("/api/account/links", json={"label": "extension"}, headers=signed_in(a))
    assert len(client.get("/api/account/links", headers=signed_in(a)).json()["links"]) == accounts.MAX_LINKS


def test_mcp_resolves_a_device_key_to_the_account(monkeypatch):
    from mcp_server import server as mcp

    sub = "google:mcp-user"
    key = client.post("/api/account/links", json={"label": "assistant"}, headers=signed_in(sub)).json()["key"]
    assert accounts.resolve_client(key) == accounts.account_key(sub)
    monkeypatch.setenv("DOCUMIND_CLIENT_ID", key)                             # stdio
    assert mcp.client_id() == accounts.account_key(sub)
    monkeypatch.setenv("DOCUMIND_CLIENT_ID", accounts.account_key(sub))       # a raw account key is refused
    with pytest.raises(mcp.NotConnected):
        mcp.client_id()


# ── Delete ──

def test_delete_account_removes_every_row_file_and_link(tmp_path):
    from config import UPLOAD_DIR

    sub = f"github:{uuid.uuid4().int % 10**8}"
    key = accounts.account_key(sub)
    doc = _add_doc(key, "gone.txt")
    second = _add_doc(key, "also-gone.txt")      # two or more: each one's cleanup must not wait on the other's lock
    path = os.path.join(UPLOAD_DIR, f"{doc}.txt")
    with open(path, "w") as f:
        f.write("text")
    session, message = _add_chat(key, doc)
    from services.queue import Job

    db = SessionLocal()
    try:
        db.add(DocArtifact(doc_id=doc, kind="brief", params_hash="h", status="ready", client_id=key))
        db.add_all([Job(key=f"ingest:{d}", kind="ingest", ref=d, client_id=key, status="done") for d in (doc, second)])
        db.commit()
    finally:
        db.close()
    link = client.post("/api/account/links", json={"label": "extension"}, headers=signed_in(sub)).json()["key"]
    other = _add_doc(str(uuid.uuid4()), "someone-else.txt")

    r = client.delete("/api/account", headers=signed_in(sub)).json()["deleted"]
    assert r["documents"] == 2 and r["sessions"] == 1 and r["links"] == 1
    assert not os.path.exists(path)
    db = SessionLocal()
    try:
        assert db.query(Document).filter(Document.client_id == key).count() == 0
        assert db.query(Message).filter(Message.session_id == session).count() == 0
        assert db.query(Feedback).filter(Feedback.client_id == key).count() == 0
        assert db.query(ShareLink).filter(ShareLink.client_id == key).count() == 0
        assert db.query(DocArtifact).filter(DocArtifact.doc_id == doc).count() == 0
        assert db.get(accounts.User, key) is None
        assert db.get(Document, other) is not None                            # nobody else's data is touched
    finally:
        db.close()
    assert client.get("/api/documents/", headers={"X-Client-Id": link}).status_code == 401
    assert client.delete("/api/account", headers={"X-Client-Id": str(uuid.uuid4())}).status_code == 401
