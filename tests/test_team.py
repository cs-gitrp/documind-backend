"""
2.3 team spaces (services/access.py, services/team.py, routers/team.py): who can join a collection, what members can
read and do, and above all what they can't: every read of a teammate's document is tried before joining, as a member,
and after leaving.
"""

import datetime as dt
import json
import os
import uuid

import pytest
from fastapi.testclient import TestClient

from config import INDEX_DIR, UPLOAD_DIR
from main import app
from models.database import (
    ChatSession,
    Collection,
    CollectionInvite,
    CollectionMember,
    Comment,
    DocArtifact,
    Document,
    Message,
    Pin,
    SessionLocal,
    init_db,
)
from routers import chat
from services import access, accounts, team
from services.demo import DEMO_CLIENT

init_db()
client = TestClient(app)


def _h(who: str) -> dict:
    return {"X-Client-Id": who}


def _id() -> str:
    return f"web-{uuid.uuid4()}"


def _call(who, method, path, body=None):
    return client.request(method, f"/api/collections{path}", json=body, headers=_h(who))


def _doc(owner: str, name: str = "lease.txt", text: str = "Rent is due on the fifth of each month.") -> str:
    """A real indexed text document: a row, the file and the passages (no vectors: searching is faked)."""
    doc_id = str(uuid.uuid4())
    with SessionLocal() as db:
        db.add(Document(id=doc_id, filename=name, file_type="txt", file_size=10, status="indexed", client_id=owner))
        db.commit()
    with open(os.path.join(UPLOAD_DIR, f"{doc_id}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(INDEX_DIR, f"{doc_id}_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"chunks": [text, "Pets need written consent."], "pages": [1, 1]}, f)
    return doc_id


def _collection(owner, docs=(), name="Flat hunt"):
    r = client.post("/api/collections", json={"name": name, "document_ids": list(docs)}, headers=_h(owner))
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _link(owner, cid, role="viewer"):
    _call(owner, "PUT", f"/{cid}/team/me", {"name": "Asha"})
    r = _call(owner, "POST", f"/{cid}/team/invites", {"role": role})
    assert r.status_code == 200, r.text
    return r.json()


def _join(who, token, name="Ravi"):
    return _call(who, "POST", "/invites/accept", {"token": token, "name": name})


def _member_id(owner, cid, name):
    return next(m["id"] for m in _call(owner, "GET", f"/{cid}/team").json()["members"] if m["name"] == name)


@pytest.fixture
def space():
    """Asha's collection with her lease; Ravi has joined as a viewer."""
    owner, member = _id(), _id()
    doc = _doc(owner)
    cid = _collection(owner, [doc])
    link = _link(owner, cid)
    assert _join(member, link["token"]).status_code == 200
    return {"owner": owner, "member": member, "doc": doc, "cid": cid, "token": link["token"]}


def _reads(who, s) -> dict[str, int]:
    """Every way to open a document (or the collection holding it) by id."""
    d, c = s["doc"], s["cid"]
    h = _h(who)
    return {
        "passage": client.get(f"/api/documents/{d}/chunks/0", headers=h).status_code,
        "page": client.get(f"/api/documents/{d}/pages/1/text", headers=h).status_code,
        "file": client.get(f"/api/documents/{d}/download", headers=h).status_code,
        "view": client.get(f"/api/documents/{d}/artifacts/brief", headers=h).status_code,
        "versions": client.get(f"/api/documents/{d}/versions", headers=h).status_code,
        "pin": client.post("/api/pins", json={"kind": "passage", "doc_id": d, "chunk_id": 0}, headers=h).status_code,
        "collection": client.get(f"/api/collections/{c}", headers=h).status_code,
        "map": client.get(f"/api/collections/{c}/map", headers=h).status_code,
        "team": client.get(f"/api/collections/{c}/team", headers=h).status_code,
        "comments": client.get(f"/api/collections/{c}/comments", headers=h).status_code,
        "search": client.get("/api/search/passages", params={"q": "rent", "collection_id": c}, headers=h).status_code,
    }


# ── Who can read ──

def test_a_member_can_open_everything_and_a_stranger_nothing(space, monkeypatch):
    from services import passage_search

    monkeypatch.setattr(passage_search, "search", lambda docs, q, n: {"results": [], "searched": len(docs), "ms": 0})
    assert set(_reads(space["member"], space).values()) == {200}
    stranger = _reads(_id(), space)
    assert set(stranger.values()) <= {403, 404}, stranger
    assert stranger["file"] == 403 and stranger["collection"] == 404


def test_removing_a_member_closes_every_door_at_once(space):
    _call(space["owner"], "DELETE", f"/{space['cid']}/team/members/{_member_id(space['owner'], space['cid'], 'Ravi')}")
    after = _reads(space["member"], space)
    assert set(after.values()) <= {403, 404}, after
    assert _call(space["member"], "GET", "").json() == []


def test_a_member_never_gets_owner_powers_over_a_teammates_document(space):
    h, d, c = _h(space["member"]), space["doc"], space["cid"]
    assert client.delete(f"/api/documents/{d}", headers=h).status_code == 404
    assert client.patch(f"/api/documents/{d}", json={"filename": "mine.txt"}, headers=h).status_code == 404
    assert client.put(f"/api/documents/{d}/previous", json={"previous_id": None}, headers=h).status_code == 404
    assert _call(space["member"], "PATCH", f"/{c}", {"name": "Mine now"}).status_code == 403
    assert _call(space["member"], "DELETE", f"/{c}").status_code == 403
    assert _call(space["member"], "POST", f"/{c}/team/invites", {"role": "editor"}).status_code == 403
    assert _call(space["member"], "DELETE", f"/{c}/documents/{d}").status_code == 403
    # it isn't in their own library, storage or search either
    assert d not in [x["id"] for x in client.get("/api/documents/", headers=h).json()]


def test_access_cannot_be_passed_on(space):
    """A member can't put a teammate's document into a collection of their own and share that."""
    own = _collection(space["member"], name="Leak")
    r = _call(space["member"], "POST", f"/{own}/documents", {"document_ids": [space["doc"]]})
    assert r.status_code == 400 and "aren't yours" in r.json()["detail"]
    # even a row forced into the table gives a third person nothing: its owner isn't in that collection
    from models.database import CollectionDocument

    with SessionLocal() as db:
        db.add(CollectionDocument(collection_id=own, document_id=space["doc"]))
        db.commit()
    third = _id()
    assert _join(third, _link(space["member"], own)["token"], "Third").status_code == 200
    assert client.get(f"/api/documents/{space['doc']}/chunks/0", headers=_h(third)).status_code == 404
    assert _call(third, "GET", f"/{own}").json()["document_list"] == []


def test_the_feature_switch_makes_every_collection_private_again(space, monkeypatch):
    monkeypatch.setenv("FEATURE_TEAM_SPACES", "0")
    assert set(_reads(space["member"], space).values()) <= {403, 404}
    assert _call(space["owner"], "GET", f"/{space['cid']}").status_code == 200


# ── Documents come and go with their owner ──

def test_an_editor_adds_their_own_documents_and_they_leave_together():
    owner, editor = _id(), _id()
    cid = _collection(owner, [_doc(owner)])
    _join(editor, _link(owner, cid, "editor")["token"], "Meera")
    theirs = _doc(editor, "quote.txt")
    full = _call(editor, "POST", f"/{cid}/documents", {"document_ids": [theirs]}).json()
    assert [(d["filename"], d["mine"], d["added_by"]) for d in full["document_list"]] == [("lease.txt", False, "Asha"), ("quote.txt", True, None)]
    seen = _call(owner, "GET", f"/{cid}").json()["document_list"]
    assert [(d["mine"], d["added_by"]) for d in seen] == [(True, None), (False, "Meera")]
    assert client.get(f"/api/documents/{theirs}/chunks/0", headers=_h(owner)).status_code == 200

    # Meera leaves: her document goes with her, at once, and the links she could use are untouched for others
    assert _call(editor, "DELETE", f"/{cid}/team/members/{_member_id(editor, cid, 'Meera')}").status_code == 200
    assert client.get(f"/api/documents/{theirs}/chunks/0", headers=_h(owner)).status_code == 404
    assert [d["filename"] for d in _call(owner, "GET", f"/{cid}").json()["document_list"]] == ["lease.txt"]
    assert len(_call(owner, "GET", f"/{cid}/team").json()["invites"]) == 1


def test_a_viewer_cannot_add_until_made_an_editor(space):
    mine = _doc(space["member"])
    assert _call(space["member"], "POST", f"/{space['cid']}/documents", {"document_ids": [mine]}).status_code == 403
    mid = _member_id(space["owner"], space["cid"], "Ravi")
    assert _call(space["member"], "PATCH", f"/{space['cid']}/team/members/{mid}", {"role": "editor"}).status_code == 403
    assert _call(space["owner"], "PATCH", f"/{space['cid']}/team/members/{mid}", {"role": "editor"}).status_code == 200
    assert _call(space["member"], "POST", f"/{space['cid']}/documents", {"document_ids": [mine]}).status_code == 200
    assert _call(space["member"], "DELETE", f"/{space['cid']}/documents/{mine}").status_code == 200


def test_a_teammates_download_link_lasts_an_hour():
    from services import links

    owner, member = _id(), _id()
    cid = _collection(owner, [_doc(owner)])
    _join(member, _link(owner, cid)["token"])
    doc = _call(member, "GET", f"/{cid}").json()["document_list"][0]
    assert client.get(f"/api/documents/{doc['id']}/download", params={"t": doc["download_token"]}).status_code == 200
    soon, later = dt.datetime.now().timestamp() + 3500, dt.datetime.now().timestamp() + 3700
    assert links.valid(doc["id"], doc["download_token"], now=soon) and not links.valid(doc["id"], doc["download_token"], now=later)


# ── Views that quote two documents ──

def _artifact(doc_id, kind, params) -> str:
    aid = str(uuid.uuid4())
    with SessionLocal() as db:
        db.add(DocArtifact(id=aid, doc_id=doc_id, kind=kind, params=json.dumps(params), params_hash="x", status="ready",
                           payload=json.dumps({"secret": "text of the other document"})))
        db.commit()
    return aid


@pytest.mark.parametrize("kind,key", [("compare", "with"), ("changes", "against")])
def test_a_comparison_needs_access_to_both_documents(space, kind, key):
    private = _doc(space["owner"], "private.txt")                  # the owner's, not in the collection
    h = _h(space["member"])
    aid = _artifact(space["doc"], kind, {key: private})
    for r in (client.get(f"/api/artifacts/{aid}", headers=h),
              client.get(f"/api/artifacts/{aid}/events", headers=h),
              client.get(f"/api/documents/{space['doc']}/artifacts/{kind}", params={key: private}, headers=h),
              client.post(f"/api/documents/{space['doc']}/artifacts/{kind}", json={key: private}, headers=h)):
        assert r.status_code == 404 and "secret" not in r.text, r.text
    assert client.get(f"/api/artifacts/{aid}", headers=_h(space["owner"])).status_code == 200


def test_a_teammate_does_not_see_the_names_of_versions_outside_the_collection(space):
    older = _doc(space["owner"], "confidential-draft.txt")
    with SessionLocal() as db:
        db.get(Document, space["doc"]).previous_id = older
        db.commit()
    names = lambda who: [v["filename"] for v in client.get(f"/api/documents/{space['doc']}/versions", headers=_h(who)).json()["versions"]]  # noqa: E731
    assert names(space["owner"]) == ["confidential-draft.txt", "lease.txt"] and names(space["member"]) == ["lease.txt"]


def test_documents_of_two_people_compare_only_inside_a_collection_they_share(space):
    mine, stray = _doc(space["member"]), _doc(space["member"])
    mid = _member_id(space["owner"], space["cid"], "Ravi")
    _call(space["owner"], "PATCH", f"/{space['cid']}/team/members/{mid}", {"role": "editor"})
    _call(space["member"], "POST", f"/{space['cid']}/documents", {"document_ids": [mine]})
    with SessionLocal() as db:
        a, b, c = (db.get(Document, i) for i in (space["doc"], mine, stray))
        assert access.share_a_collection(db, a, b) and not access.share_a_collection(db, a, c)
    _call(space["member"], "DELETE", f"/{space['cid']}/team/members/{mid}")
    with SessionLocal() as db:
        assert not access.share_a_collection(db, db.get(Document, space["doc"]), db.get(Document, mine))


# ── Chat ──

@pytest.fixture
def searched(monkeypatch):
    """Fakes searching and the model; records which documents each question searched."""
    from services import library_search

    seen = []

    def search(docs, q, top_k=5, **kw):
        seen.append({d.filename for d in docs})
        return [{"chunk": "Rent is due on the fifth.", "page": 1, "chunk_id": 0, "doc_id": d.id, "doc_name": d.filename,
                 "rrf_score": 0.5, "rerank_score": 0.9} for d in docs]

    monkeypatch.setattr(library_search, "search", search)
    monkeypatch.setattr(chat, "stream_response", lambda messages, temperature: iter(["On the fifth [1]."]))
    monkeypatch.setattr(chat.web_lookup, "gap", lambda *a, **k: None)
    return seen


def _ask(who, **body):
    return client.post("/api/chat/", json={"query": "When is the rent due?", "mode": "rag", "web": False, "notion": False, **body}, headers=_h(who))


def test_a_member_asks_the_collection_and_loses_it_on_leaving(space, searched):
    _doc(space["member"], "own-private.txt")                        # never searched for the collection
    r = _ask(space["member"], collection_id=space["cid"])
    assert r.status_code == 200 and "fifth" in r.text and searched == [{"lease.txt"}]
    session = r.text.split("__SESSION_ID__")[1].split("__SOURCES__")[0]
    # chats are each person's own
    assert session not in [s["id"] for s in client.get("/api/chat/sessions", headers=_h(space["owner"])).json()]

    _call(space["member"], "DELETE", f"/{space['cid']}/team/members/{_member_id(space['owner'], space['cid'], 'Ravi')}")
    again = _ask(space["member"], session_id=session)
    assert again.status_code == 200 and "can't ask this collection any more" in again.text and len(searched) == 1
    assert _ask(space["member"], collection_id=space["cid"]).status_code == 404
    assert _ask(space["member"], document_id=space["doc"]).status_code == 404
    _ask(space["member"], document_ids=[space["doc"]])
    assert {"lease.txt"} not in searched[1:]


def test_the_whole_library_never_includes_a_teammates_documents(space, searched):
    _doc(space["member"], "own.txt")
    _ask(space["member"])
    assert searched == [{"own.txt"}]


def test_follow_ups_on_an_old_answer_stop_with_the_access(space, monkeypatch):
    from services import followups

    monkeypatch.setattr(followups, "suggest", lambda q, a, p, doc_id: {"kind": "next", "questions": [f"about {doc_id}"]})
    sid, mid = str(uuid.uuid4()), str(uuid.uuid4())
    with SessionLocal() as db:
        db.add(ChatSession(id=sid, title="t", client_id=space["member"], sources="collection:" + space["cid"]))
        db.add(Message(id=mid, session_id=sid, role="assistant", content="x", sources=json.dumps([{"doc_id": space["doc"], "text": "t", "page": 1}])))
        db.commit()
    _call(space["owner"], "DELETE", f"/{space['cid']}/team/members/{_member_id(space['owner'], space['cid'], 'Ravi')}")
    assert client.get(f"/api/chat/messages/{mid}/followups", headers=_h(space["member"])).json()["questions"] == []


# ── Invites ──

def test_the_preview_says_enough_to_decide_and_no_more(space):
    p = _call(_id(), "POST", "/invites/preview", {"token": space["token"]}).json()
    assert p == {"collection_id": None, "name": "Flat hunt", "role": "viewer", "invited_by": "Asha", "members": 2, "documents": 1}
    assert _call(space["member"], "POST", "/invites/preview", {"token": space["token"]}).json()["collection_id"] == space["cid"]


def test_client_ids_and_tokens_never_leave_the_server(space):
    _call(space["member"], "POST", f"/{space['cid']}/comments", {"body": "Hello"})
    for who in (space["owner"], space["member"]):
        for path in ("", f"/{space['cid']}", f"/{space['cid']}/team", f"/{space['cid']}/comments"):
            text = _call(who, "GET", path).text
            assert space["owner"] not in text and space["member"] not in text and space["token"] not in text, path
    with SessionLocal() as db:
        assert db.query(CollectionInvite).filter(CollectionInvite.token_hash == space["token"]).count() == 0


def test_a_removed_member_cannot_return_with_the_old_link(space):
    _call(space["owner"], "DELETE", f"/{space['cid']}/team/members/{_member_id(space['owner'], space['cid'], 'Ravi')}")
    assert _join(space["member"], space["token"]).status_code == 404
    assert _join(_id(), space["token"], "Friend").status_code == 404


def test_links_stop_when_turned_off_expired_used_up_or_wrong(monkeypatch):
    owner = _id()
    cid = _collection(owner)
    off = _link(owner, cid)
    assert _call(owner, "DELETE", f"/{cid}/team/invites/{off['id']}").status_code == 200
    assert _join(_id(), off["token"]).status_code == 404
    old = _link(owner, cid)
    with SessionLocal() as db:
        db.get(CollectionInvite, old["id"]).expires_at = dt.datetime(2020, 1, 1)
        db.commit()
    assert _join(_id(), old["token"]).status_code == 404
    monkeypatch.setattr(team, "INVITE_USES", 1)
    once = _link(owner, cid)
    assert _join(_id(), once["token"], "First").status_code == 200 and _join(_id(), once["token"], "Second").status_code == 404
    assert _join(_id(), "a" * 32).status_code == 404
    assert client.post("/api/collections/invites/accept", json={"token": "a" * 32, "name": "x"}).status_code == 400


def test_joining_twice_keeps_one_membership_and_the_first_role(space):
    editor = _link(space["owner"], space["cid"], "editor")
    assert _join(space["member"], editor["token"], "Ravi again").json() == {"collection_id": space["cid"]}
    assert _join(space["owner"], editor["token"], "Me").status_code == 200              # the owner opening their own link
    people = _call(space["owner"], "GET", f"/{space['cid']}/team").json()["members"]
    assert [(p["name"], p["role"], p["you"]) for p in people] == [("Asha", "owner", True), ("Ravi", "viewer", False)]


def test_a_full_collection_and_a_sixth_link_are_refused(space, monkeypatch):
    monkeypatch.setattr(team, "MAX_MEMBERS", 1)
    assert _join(_id(), space["token"], "One more").status_code == 409
    for _ in range(team.MAX_INVITES - 1):
        _link(space["owner"], space["cid"])
    assert _call(space["owner"], "POST", f"/{space['cid']}/team/invites", {"role": "viewer"}).status_code == 409


@pytest.mark.parametrize("name", ["Asha", "asha", "  ASHA ", "Ａｓｈａ", "As​ha".replace("​", "") + "‮"])
def test_nobody_can_take_someone_elses_name(space, name):
    assert _join(_id(), space["token"], name).status_code == 409


def test_a_name_is_needed_and_an_unnamed_owner_cannot_be_imitated():
    owner = _id()
    cid = _collection(owner)
    assert _call(owner, "POST", f"/{cid}/team/invites", {"role": "viewer"}).status_code == 409        # name first
    token = _link(owner, cid)["token"]
    assert _join(_id(), token, "   ").status_code == 400 and _join(_id(), token, "x" * 41).status_code == 400
    assert _join(_id(), token, "Owner").status_code == 409


# ── Comments ──

def test_a_comment_on_a_passage_quotes_it_and_gets_replies(space):
    r = _call(space["member"], "POST", f"/{space['cid']}/comments", {"body": " Is this right? \n", "doc_id": space["doc"], "chunk_id": 0})
    t = r.json()["threads"][0]
    assert t["quote"] == "Rent is due on the fifth of each month." and t["page"] == 1 and t["doc_name"] == "lease.txt"
    assert (t["author"], t["body"], t["mine"]) == ("Ravi", "Is this right?", True)
    _call(space["owner"], "PATCH", f"/{space['cid']}/comments/{t['id']}", {"resolved": True})
    t2 = _call(space["owner"], "POST", f"/{space['cid']}/comments", {"body": "Yes", "parent_id": t["id"]}).json()["threads"][0]
    assert not t2["resolved"] and [(x["author"], x["body"]) for x in t2["replies"]] == [("Asha", "Yes")]
    assert _call(space["owner"], "POST", f"/{space['cid']}/comments", {"body": "deep", "parent_id": t2["replies"][0]["id"]}).status_code == 400


def test_people_change_only_their_own_words_but_the_owner_can_remove_any(space):
    theirs = _call(space["member"], "POST", f"/{space['cid']}/comments", {"body": "from Ravi"}).json()["id"]
    owners = _call(space["owner"], "POST", f"/{space['cid']}/comments", {"body": "from Asha"}).json()["id"]
    p = f"/{space['cid']}/comments/"
    assert _call(space["owner"], "PATCH", p + theirs, {"body": "edited by Asha"}).status_code == 403
    assert _call(space["member"], "DELETE", p + owners).status_code == 403
    assert _call(space["member"], "PATCH", p + theirs, {"body": "fixed"}).json()["threads"]
    reply = _call(space["owner"], "POST", f"/{space['cid']}/comments", {"body": "noted", "parent_id": theirs})
    assert reply.status_code == 200 and _call(space["owner"], "DELETE", p + theirs).status_code == 200
    t = next(t for t in _call(space["member"], "GET", f"/{space['cid']}/comments").json()["threads"] if t["id"] == theirs)
    assert t["deleted"] and t["body"] == "" and t["author"] == "" and t["replies"][0]["body"] == "noted"
    with SessionLocal() as db:
        c = db.get(Comment, theirs)
        assert (c.body, c.author, c.client_id) == ("", "", "")                          # erased, not just hidden


def test_comments_reach_only_documents_really_in_the_collection(space):
    other = _doc(space["owner"], "private.txt")
    post = lambda **kw: _call(space["member"], "POST", f"/{space['cid']}/comments", {"body": "x", **kw}).status_code  # noqa: E731
    assert post(doc_id=other) == 404 and post(doc_id=space["doc"], chunk_id=99) == 404 and post(doc_id=space["doc"], chunk_id=-1) == 404
    assert post(body="  ") == 400 and post(body="y" * 2001) == 400
    assert post(doc_id=space["doc"]) == 200
    _call(space["owner"], "DELETE", f"/{space['cid']}/documents/{space['doc']}")
    assert _call(space["member"], "GET", f"/{space['cid']}/comments").json()["threads"] == []


def test_new_comments_are_counted_until_read(space):
    unread = lambda who: _call(who, "GET", "").json()[0]["unread"]  # noqa: E731
    _call(space["member"], "POST", f"/{space['cid']}/comments", {"body": "one"})
    _call(space["member"], "POST", f"/{space['cid']}/comments", {"body": "two"})
    assert unread(space["owner"]) == 2 and unread(space["member"]) == 0
    _call(space["owner"], "GET", f"/{space['cid']}/comments")
    assert unread(space["owner"]) == 0


# ── Accounts, deletion, retention ──

def test_signing_in_keeps_the_place_in_a_collection(space):
    user = accounts.account_key(f"google:{uuid.uuid4()}")
    accounts.claim_device(user, space["member"])
    with SessionLocal() as db:
        assert access.find(db, space["cid"], user)[1] == "viewer" and access.find(db, space["cid"], space["member"])[1] is None


def test_signing_in_merges_two_places_in_one_collection(space):
    """The browser owns the collection and the account had joined it: one person, the owner."""
    user = accounts.account_key(f"google:{uuid.uuid4()}")
    with SessionLocal() as db:
        db.add(CollectionMember(collection_id=space["cid"], client_id=user, name="Asha at work", role="editor"))
        db.commit()
    accounts.claim_device(user, space["owner"])
    with SessionLocal() as db:
        assert access.find(db, space["cid"], user)[1] == "owner"
        assert db.query(CollectionMember).filter_by(collection_id=space["cid"], client_id=user).count() == 1
        assert team.counts(db, [db.get(Collection, space["cid"])])[space["cid"]] == 1


def test_deleting_an_account_removes_its_documents_place_and_words(space):
    user = accounts.account_key(f"google:{uuid.uuid4()}")
    _call(space["owner"], "PATCH", f"/{space['cid']}/team/members/{_member_id(space['owner'], space['cid'], 'Ravi')}", {"role": "editor"})
    mine = _doc(space["member"], "mine.txt")
    _call(space["member"], "POST", f"/{space['cid']}/documents", {"document_ids": [mine]})
    _call(space["member"], "POST", f"/{space['cid']}/comments", {"body": "my words"})
    _call(space["owner"], "POST", f"/{space['cid']}/comments", {"body": "on yours", "doc_id": mine})
    accounts.claim_device(user, space["member"])
    accounts.delete_account(user)
    full = _call(space["owner"], "GET", f"/{space['cid']}")
    assert [d["filename"] for d in full.json()["document_list"]] == ["lease.txt"] and full.json()["people"] == 0
    with SessionLocal() as db:
        bodies = [c.body for c in db.query(Comment).filter(Comment.collection_id == space["cid"])]
        assert "my words" not in bodies and "on yours" not in bodies


@pytest.mark.parametrize("how", ["collection", "account", "retention"])
def test_a_collection_that_goes_takes_its_members_links_and_comments(space, how):
    from services import persistence

    _call(space["member"], "POST", f"/{space['cid']}/comments", {"body": "hello"})
    pin = client.post("/api/pins", json={"kind": "passage", "doc_id": space["doc"], "chunk_id": 0, "collection_id": space["cid"]}, headers=_h(space["member"])).json()
    if how == "collection":
        assert _call(space["owner"], "DELETE", f"/{space['cid']}").status_code == 200
    elif how == "account":
        user = accounts.account_key(f"google:{uuid.uuid4()}")
        accounts.claim_device(user, space["owner"])
        accounts.delete_account(user)
    else:
        with SessionLocal() as db:
            db.get(Collection, space["cid"]).updated_at = dt.datetime(2020, 1, 1)
            db.commit()
        persistence.prune()
    with SessionLocal() as db:
        for model in (CollectionMember, CollectionInvite, Comment):
            assert db.query(model).filter(model.collection_id == space["cid"]).count() == 0, model
        assert db.get(Pin, pin["id"]).collection_id is None                # the member's own pin stays, in their general notebook
    assert _call(space["member"], "GET", f"/{space['cid']}").status_code == 404


def test_samples_stay_open_and_give_no_one_anything_else(space):
    demo = _doc(DEMO_CLIENT, "sample.txt")
    _call(space["owner"], "POST", f"/{space['cid']}/documents", {"document_ids": [demo]})
    assert {d["filename"] for d in _call(space["member"], "GET", f"/{space['cid']}").json()["document_list"]} == {"lease.txt", "sample.txt"}
    assert client.get(f"/api/documents/{demo}/chunks/0", headers=_h(_id())).status_code == 200
    with SessionLocal() as db:
        assert access.can_read(db, demo, None) and not access.can_read(db, space["doc"], None)
