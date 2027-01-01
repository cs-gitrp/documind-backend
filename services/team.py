"""
2.3 team spaces (TRD §13): sharing a collection, and comments on its documents and passages.

  * Sharing is by invite link. The link's token is 192 random bits, kept only as a hash, with a role (viewer or
    editor), an expiry and a cap on uses. Removing a member also turns off every open link, so a removed person
    can't walk back in with the link they used.
  * Nobody needs an account (DocuMind has none by default), so people give a display name when they join. Client ids
    are secrets (they are the key to someone's library): they never leave the server; members are known by a public id.
  * Viewers read, ask and comment. Editors also add their own documents. The owner manages everything else.
  * A document stays its owner's. It leaves with them (services/access.py decides what's readable on every request).
  * Comments are plain text, shown to the collection's members only, and never given to a language model.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import secrets
import unicodedata

from sqlalchemy.orm import Session

from models.database import (
    Collection,
    CollectionDocument,
    CollectionInvite,
    CollectionMember,
    Comment,
    Document,
    Pin,
    utc_iso,
)
from services import access

INVITE_DAYS = 7
INVITE_USES = 25
MAX_MEMBERS = 20             # besides the owner
MAX_INVITES = 5              # open links per collection
MAX_NAME = 40
MAX_COMMENT = 2000
MAX_COMMENTS = 500           # per collection
QUOTE = 400


class TeamError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _utc(t: dt.datetime) -> dt.datetime:
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)      # SQLite gives naive times back


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def clean_name(name: str | None) -> str:
    """A display name: no control, invisible or direction-changing characters (they could imitate someone else)."""
    name = " ".join("".join(c if not unicodedata.category(c).startswith("C") else " " for c in (name or "")).split())
    if not name:
        raise TeamError(400, "Say what the team should call you.")
    if len(name) > MAX_NAME:
        raise TeamError(400, f"Keep your name under {MAX_NAME} characters.")
    return name


def _free_name(db: Session, collection: Collection, name: str, client_id: str) -> str:
    key = unicodedata.normalize("NFKC", name).casefold()
    taken = {unicodedata.normalize("NFKC", m.name).casefold(): m.name for m in db.query(CollectionMember).filter(
        CollectionMember.collection_id == collection.id, CollectionMember.client_id != client_id)}
    if collection.client_id != client_id:
        taken.setdefault("owner", "Owner")                 # what an unnamed owner is shown as
    if key in taken:
        raise TeamError(409, f"Someone here is already called {taken[key]}. Pick another name.")
    return name


# ── Members ──

def member(db: Session, collection_id: str, client_id: str) -> CollectionMember | None:
    return db.query(CollectionMember).filter(CollectionMember.collection_id == collection_id,
                                             CollectionMember.client_id == client_id).first()


def name_of(db: Session, collection: Collection, client_id: str) -> str:
    m = member(db, collection.id, client_id)
    return m.name if m else ("Owner" if client_id == collection.client_id else "A former member")


def set_name(db: Session, collection: Collection, client_id: str, name: str) -> CollectionMember:
    """The caller's display name here (the owner gets a member row the first time they share)."""
    name = _free_name(db, collection, clean_name(name), client_id)
    m = member(db, collection.id, client_id)
    if m is None:
        if collection.client_id != client_id:
            raise TeamError(404, "Collection not found")
        m = CollectionMember(collection_id=collection.id, client_id=client_id, name=name, role="owner", seen_at=_now())
        db.add(m)
    m.name = name
    db.flush()
    return m


def members(db: Session, collection: Collection, me: str) -> list[dict]:
    """Owner first, then by when they joined. Client ids stay here."""
    rows = db.query(CollectionMember).filter(CollectionMember.collection_id == collection.id).order_by(CollectionMember.joined_at).all()
    out = []
    for m in rows:
        is_owner = m.client_id == collection.client_id
        if not is_owner and m.role not in access.MEMBER_ROLES:
            continue
        out.append({"id": m.id, "name": m.name, "role": "owner" if is_owner else m.role, "you": m.client_id == me,
                    "joined": utc_iso(m.joined_at)})
    if not any(m["role"] == "owner" for m in out):
        out.insert(0, {"id": None, "name": "Owner", "role": "owner", "you": collection.client_id == me,
                       "joined": utc_iso(collection.created_at)})
    out.sort(key=lambda m: m["role"] != "owner")
    return out


def counts(db: Session, rows: list[Collection]) -> dict[str, int]:
    """People in each collection besides its owner."""
    owners = {r.id: r.client_id for r in rows}
    out = dict.fromkeys(owners, 0)
    if rows:
        q = db.query(CollectionMember.collection_id, CollectionMember.client_id).filter(
            CollectionMember.collection_id.in_(list(owners)), CollectionMember.role.in_(access.MEMBER_ROLES))
        for cid, who in q:
            out[cid] += who != owners[cid]
    return out


def _by_id(db: Session, collection: Collection, member_id: str) -> CollectionMember:
    m = db.query(CollectionMember).filter(CollectionMember.id == member_id, CollectionMember.collection_id == collection.id).first()
    if m is None or m.client_id == collection.client_id:
        raise TeamError(404, "That person isn't in this collection.")
    return m


def set_role(db: Session, collection: Collection, member_id: str, role: str) -> None:
    _by_id(db, collection, member_id).role = role


def remove(db: Session, collection: Collection, member_id: str, by: str) -> None:
    """The owner removes someone, or a member leaves. Their documents leave with them; their comments stay."""
    m = _by_id(db, collection, member_id)
    if by != collection.client_id and m.client_id != by:
        raise TeamError(403, "Only the collection's owner can remove people.")
    theirs = [d for (d,) in db.query(Document.id).join(CollectionDocument, CollectionDocument.document_id == Document.id)
              .filter(Document.client_id == m.client_id, CollectionDocument.collection_id == collection.id)]
    if theirs:
        db.query(CollectionDocument).filter(CollectionDocument.collection_id == collection.id,
                                            CollectionDocument.document_id.in_(theirs)).delete(synchronize_session=False)
    # their notebook pins move to their general notebook
    db.query(Pin).filter(Pin.collection_id == collection.id, Pin.client_id == m.client_id).update(
        {"collection_id": None}, synchronize_session=False)
    if by == collection.client_id:
        db.query(CollectionInvite).filter(CollectionInvite.collection_id == collection.id).delete(synchronize_session=False)
    db.delete(m)
    collection.updated_at = _now()


# ── Invites ──

def invite(db: Session, collection: Collection, role: str, owner: str) -> tuple[str, CollectionInvite]:
    """A new link. The token is returned this once; only its hash is kept."""
    db.query(CollectionInvite).filter(CollectionInvite.collection_id == collection.id,
                                      CollectionInvite.expires_at < _now()).delete(synchronize_session=False)
    if len(invites(db, collection)) >= MAX_INVITES:
        raise TeamError(409, f"This collection has {MAX_INVITES} open links. Turn one off first.")
    token = secrets.token_urlsafe(24)
    row = CollectionInvite(collection_id=collection.id, client_id=owner, token_hash=_hash(token), role=role,
                           expires_at=_now() + dt.timedelta(days=INVITE_DAYS), uses=0, created_at=_now())
    db.add(row)
    db.flush()
    return token, row


def invite_dict(i: CollectionInvite) -> dict:
    return {"id": i.id, "role": i.role, "uses": i.uses, "max_uses": INVITE_USES, "expires_at": utc_iso(i.expires_at),
            "created_at": utc_iso(i.created_at)}


def invites(db: Session, collection: Collection) -> list[dict]:
    rows = db.query(CollectionInvite).filter(CollectionInvite.collection_id == collection.id,
                                             CollectionInvite.uses < INVITE_USES).order_by(CollectionInvite.created_at.desc())
    return [invite_dict(i) for i in rows if _utc(i.expires_at) > _now()]


def revoke_invite(db: Session, collection: Collection, invite_id: str) -> None:
    n = db.query(CollectionInvite).filter(CollectionInvite.id == invite_id, CollectionInvite.collection_id == collection.id).delete(
        synchronize_session=False)
    if not n:
        raise TeamError(404, "That link is already off.")


def open_invite(db: Session, token: str) -> tuple[CollectionInvite, Collection]:
    row = db.query(CollectionInvite).filter(CollectionInvite.token_hash == _hash(token)).first()
    col = db.query(Collection).filter(Collection.id == row.collection_id).first() if row else None
    if row is None or col is None or row.uses >= INVITE_USES or _utc(row.expires_at) <= _now():
        raise TeamError(404, "This invite has expired or was turned off. Ask for a new link.")
    return row, col


def accept(db: Session, token: str, client_id: str, name: str) -> Collection:
    row, col = open_invite(db, token)
    if access.role(db, col, client_id):
        return col                                       # already in: the role they have stays
    name = _free_name(db, col, clean_name(name), client_id)
    if counts(db, [col])[col.id] >= MAX_MEMBERS:
        raise TeamError(409, f"This collection is full ({MAX_MEMBERS} people).")
    # counted in the database, so two people opening the last place at once can't both take it
    taken = db.query(CollectionInvite).filter(CollectionInvite.id == row.id, CollectionInvite.uses < INVITE_USES).update(
        {"uses": CollectionInvite.uses + 1}, synchronize_session=False)
    if not taken:
        raise TeamError(404, "This invite has expired or was turned off. Ask for a new link.")
    db.add(CollectionMember(collection_id=col.id, client_id=client_id, name=name, role=row.role, seen_at=_now()))
    col.updated_at = _now()
    return col


# ── Comments ──

def _quote(doc_id: str, chunk_id: int) -> tuple[str, int]:
    """The passage's opening words (copied by the server, so a comment can't misquote it) and its page."""
    from services import sources

    try:
        meta = sources._meta(doc_id)
        if chunk_id < 0:
            raise IndexError(chunk_id)
        text = meta["chunks"][chunk_id]
    except (FileNotFoundError, IndexError) as e:
        raise TeamError(404, "That passage isn't in the document any more.") from e
    page = (meta.get("pages") or [1] * len(meta["chunks"]))[chunk_id]
    return " ".join(text.split())[:QUOTE], int(page)


def _doc_names(db: Session, collection: Collection) -> dict[str, str]:
    return {d.id: d.filename for d in db.query(Document).filter(access.in_collection(collection.id))}


def comments(db: Session, collection: Collection, me: str, doc_id: str | None = None) -> list[dict]:
    """Threads, newest activity first, each with its replies in order. Comments on documents no longer in the
    collection aren't shown."""
    names = _doc_names(db, collection)
    q = db.query(Comment).filter(Comment.collection_id == collection.id)
    if doc_id:
        q = q.filter(Comment.doc_id == doc_id)
    rows = [c for c in q.order_by(Comment.created_at) if c.doc_id is None or c.doc_id in names]
    owner = collection.client_id == me

    def out(c: Comment) -> dict:
        mine = not c.deleted and c.client_id == me
        return {"id": c.id, "author": c.author, "body": c.body, "deleted": bool(c.deleted), "mine": mine,
                "can_delete": not c.deleted and (mine or owner), "edited": bool(c.edited),
                "created_at": utc_iso(c.created_at)}

    threads, last = {}, {}
    for c in rows:
        if c.parent_id is None:
            threads[c.id] = {**out(c), "doc_id": c.doc_id, "doc_name": names.get(c.doc_id), "chunk_id": c.chunk_id,
                             "page": c.page, "quote": c.quote, "resolved": bool(c.resolved), "replies": []}
            last[c.id] = c.created_at
    for c in rows:
        if c.parent_id in threads:
            threads[c.parent_id]["replies"].append(out(c))
            last[c.parent_id] = c.created_at
    live = [t for t in threads.values() if not (t["deleted"] and all(r["deleted"] for r in t["replies"]))]
    return sorted(live, key=lambda t: _utc(last[t["id"]]), reverse=True)     # a row just saved has a time zone, a read one hasn't


def unread(db: Session, collection_ids: list[str], me: str) -> dict[str, int]:
    """Comments by others since this person last opened each collection's discussion."""
    if not collection_ids:
        return {}
    rows = db.query(CollectionMember).filter(CollectionMember.client_id == me, CollectionMember.collection_id.in_(collection_ids)).all()
    out = {}
    for m in rows:
        q = db.query(Comment.id).filter(Comment.collection_id == m.collection_id, Comment.client_id != me, Comment.deleted.is_(False))
        out[m.collection_id] = (q.filter(Comment.created_at > m.seen_at) if m.seen_at else q).count()
    return out


def mark_seen(db: Session, collection_id: str, me: str) -> None:
    m = member(db, collection_id, me)
    if m:
        m.seen_at = _now()


def _text(body: str) -> str:
    body = "\n".join(line.rstrip() for line in (body or "").strip().splitlines())
    if not body:
        raise TeamError(400, "Write something first.")
    if len(body) > MAX_COMMENT:
        raise TeamError(400, f"Keep a comment under {MAX_COMMENT} characters.")
    return body


def add_comment(db: Session, collection: Collection, me: str, body: str, *, parent_id: str | None = None,
                doc_id: str | None = None, chunk_id: int | None = None) -> Comment:
    body = _text(body)
    if db.query(Comment).filter(Comment.collection_id == collection.id).count() >= MAX_COMMENTS:
        raise TeamError(409, f"This collection has reached {MAX_COMMENTS} comments.")
    quote = page = None
    if parent_id:
        parent = comment(db, collection, parent_id)
        if parent.parent_id:
            raise TeamError(400, "Reply to the first comment in the thread.")
        doc_id, chunk_id = parent.doc_id, parent.chunk_id
        parent.resolved = False                          # a reply reopens a resolved thread
    elif doc_id:
        if doc_id not in _doc_names(db, collection):
            raise TeamError(404, "That document isn't in this collection.")
        if chunk_id is not None:
            quote, page = _quote(doc_id, chunk_id)
    else:
        chunk_id = None
    c = Comment(collection_id=collection.id, parent_id=parent_id, doc_id=doc_id, chunk_id=chunk_id, page=page, quote=quote,
                body=body, client_id=me, author=name_of(db, collection, me), created_at=_now())
    db.add(c)
    collection.updated_at = _now()                       # a collection people talk in isn't an unused one
    mark_seen(db, collection.id, me)
    return c


def comment(db: Session, collection: Collection, comment_id: str) -> Comment:
    c = db.query(Comment).filter(Comment.id == comment_id, Comment.collection_id == collection.id).first()
    if c is None or (c.doc_id and c.doc_id not in _doc_names(db, collection)):
        raise TeamError(404, "That comment isn't here any more.")
    return c


def edit_comment(db: Session, collection: Collection, me: str, comment_id: str, body: str) -> None:
    c = comment(db, collection, comment_id)
    if c.deleted or c.client_id != me:
        raise TeamError(403, "You can only edit your own comments.")
    c.body, c.edited = _text(body), True


def resolve(db: Session, collection: Collection, comment_id: str, done: bool) -> None:
    c = comment(db, collection, comment_id)
    if c.parent_id:
        raise TeamError(400, "Only a whole thread can be resolved.")
    c.resolved = done


def _erase(c: Comment) -> None:
    """The words and the author go; the place stays, so other people's replies keep their thread."""
    c.body, c.author, c.client_id, c.deleted = "", "", "", True


def delete_comment(db: Session, collection: Collection, me: str, comment_id: str) -> None:
    c = comment(db, collection, comment_id)
    if c.deleted or (c.client_id != me and collection.client_id != me):
        raise TeamError(403, "You can only delete your own comments.")
    _erase(c)


# ── Clean-up ──

def forget_collection(db: Session, collection_id: str) -> None:
    """Members, links and comments go, and everyone's pins from it move to their own general notebook."""
    from services.pins import forget_collection as unpin

    unpin(db, collection_id)
    for model in (CollectionMember, CollectionInvite, Comment):
        db.query(model).filter(model.collection_id == collection_id).delete(synchronize_session=False)


def forget_document(db: Session, document_id: str) -> None:
    db.query(Comment).filter(Comment.doc_id == document_id).delete(synchronize_session=False)


def forget_client(db: Session, client_id: str) -> None:
    """A deleted account: out of every collection, and its comments' words are erased."""
    for c in db.query(Comment).filter(Comment.client_id == client_id).all():
        _erase(c)
    db.flush()                      # before a bulk delete of the same comments: a pending edit of a deleted row fails the commit
    for model in (CollectionMember, CollectionInvite):
        db.query(model).filter(model.client_id == client_id).delete(synchronize_session=False)


def merge_client(db: Session, device_id: str, user_id: str) -> None:
    """Before an anonymous browser's rows move into an account (accounts.claim_device): someone in the same collection
    both ways becomes one member, keeping the stronger role (the owner's, if either owns it)."""
    for d in db.query(CollectionMember).filter(CollectionMember.client_id == device_id).all():
        u = member(db, d.collection_id, user_id)
        if u is None:
            continue
        if access.RANK.get(d.role, 0) > access.RANK.get(u.role, 0):
            u.role, u.name = d.role, d.name
        u.seen_at = max((t for t in (u.seen_at, d.seen_at) if t), key=_utc, default=None)
        db.delete(d)
    db.flush()
