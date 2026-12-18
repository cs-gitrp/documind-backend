"""
Who can read what (2.3 team spaces, TRD §13). One rule, used by every endpoint that opens a document:

    a document is readable by its owner, by everyone if it's a shared sample, and by the members of a collection
    that holds it, for as long as its owner is in that collection too.

The last part is checked on every read, against the membership as it is now, so removing someone (or leaving) takes
effect at once in both directions: they lose the team's documents, and the team loses theirs.

Reading isn't owning: renaming, deleting, redacting, sending to other apps and adding a document to a collection
still need the owner (`Document.client_id == caller`, or services/demo.visible_to for "mine or a sample"). In
particular a member can't add a teammate's document to a collection of their own, so access can't be passed on.
"""

from __future__ import annotations

from sqlalchemy import exists, or_, select
from sqlalchemy.orm import Session, aliased

from models.database import Collection, CollectionDocument, CollectionMember, Document
from services import features
from services.demo import DEMO_CLIENT, visible_to

features.register("team_spaces", default=True)

RANK = {"viewer": 1, "editor": 2, "owner": 3}
MEMBER_ROLES = ("editor", "viewer")


def role(db: Session, collection: Collection | None, client_id: str | None) -> str | None:
    """'owner', 'editor', 'viewer', or None when this caller isn't in the collection."""
    if collection is None or not client_id:
        return None
    if collection.client_id == client_id:
        return "owner"
    if not features.enabled("team_spaces"):
        return None
    m = db.query(CollectionMember.role).filter(CollectionMember.collection_id == collection.id,
                                               CollectionMember.client_id == client_id).scalar()
    return m if m in MEMBER_ROLES else None               # only the collection row itself makes an owner


def find(db: Session, collection_id: str | None, client_id: str | None) -> tuple[Collection | None, str | None]:
    """The collection and the caller's role in it; (None, None) if it doesn't exist or isn't theirs to see."""
    row = db.query(Collection).filter(Collection.id == collection_id).first() if collection_id and client_id else None
    r = role(db, row, client_id)
    return (row, r) if r else (None, None)


def my_collections(client_id: str):
    """Subquery: ids of the collections this caller owns or is a member of."""
    owned = select(Collection.id).where(Collection.client_id == client_id)
    if not features.enabled("team_spaces"):
        return owned
    return owned.union(select(CollectionMember.collection_id).where(
        CollectionMember.client_id == client_id, CollectionMember.role.in_(MEMBER_ROLES)))


def _contributed(link):
    """SQL: the document's owner is the collection's owner, or one of its members."""
    by_owner = exists().where(Collection.id == link.collection_id, Collection.client_id == Document.client_id)
    if not features.enabled("team_spaces"):
        return by_owner
    return or_(by_owner, exists().where(
        CollectionMember.collection_id == link.collection_id, CollectionMember.client_id == Document.client_id,
        CollectionMember.role.in_(MEMBER_ROLES)))


def in_collection(collection_id: str):
    """SQL filter on Document: the documents this collection really holds (samples, or a current member's)."""
    link = aliased(CollectionDocument)
    return select(link.document_id).where(link.document_id == Document.id, link.collection_id == collection_id,
                                          or_(Document.client_id == DEMO_CLIENT, _contributed(link))).correlate(Document).exists()


def readable_by(client_id: str | None):
    """SQL filter on Document: what this caller may read (see the module docstring)."""
    own = visible_to(client_id)
    if not client_id or not features.enabled("team_spaces"):
        return own
    link = aliased(CollectionDocument)
    shared = select(link.document_id).where(link.document_id == Document.id, link.collection_id.in_(my_collections(client_id)),
                                            _contributed(link)).correlate(Document).exists()
    return or_(own, shared)


def can_read(db: Session, doc_id: str | None, client_id: str | None) -> bool:
    return bool(doc_id) and db.query(Document.id).filter(Document.id == doc_id, readable_by(client_id)).first() is not None


def share_a_collection(db: Session, a: Document, b: Document) -> bool:
    """Both documents are really in one same collection (so its members may compare them)."""
    la, lb = aliased(CollectionDocument), aliased(CollectionDocument)
    ids = [c for (c,) in db.query(la.collection_id).join(lb, lb.collection_id == la.collection_id)
           .filter(la.document_id == a.id, lb.document_id == b.id)]
    return any(db.query(Document.id).filter(Document.id.in_((a.id, b.id)), in_collection(c)).count() == 2 for c in ids)


# Some generated views quote a second document but are stored on the first: its text needs its own permission.
_SECOND_DOCUMENT = {"compare": "with", "changes": "against"}


def can_read_artifact(db: Session, kind: str, params: dict | None, client_id: str | None) -> bool:
    """Beyond the artifact's own document: may the caller read the other document it quotes?"""
    key = _SECOND_DOCUMENT.get(kind)
    if key is None:
        return True
    other = (params or {}).get(key)
    if not isinstance(other, str):
        return True                          # malformed: the kind's own parameter check refuses it, with a reason
    return can_read(db, other, client_id)
