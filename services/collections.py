"""
2.1 collections (workspaces): named sets of documents per owner (docs/product/PLAN-2.1.md, phase A).

A collection holds references, not copies: a document can be in several, deleting a document takes it out of
every collection, and deleting a collection leaves its documents alone. The owner is the caller's X-Client-Id as
the account middleware resolved it (services/account_middleware.py), like documents. Shared demo documents can be
added to anyone's collection; other people's documents can't.
"""

from __future__ import annotations

import datetime

from sqlalchemy.orm import Session

from models.database import Collection, CollectionDocument, Document, get_utc_now
from services import features

features.register("collections", default=True)

MAX_COLLECTIONS = 50          # per owner
MAX_DOCUMENTS = 200           # per collection
MAX_NAME = 80
MAX_DESCRIPTION = 500


class CollectionError(ValueError):
    """A request that can't be done, with a reason for the user (HTTP 400 or 409)."""


def owned(db: Session, collection_id: str, owner: str | None) -> Collection | None:
    if not owner:
        return None
    return db.query(Collection).filter(Collection.id == collection_id, Collection.client_id == owner).first()


def document_ids(db: Session, collection_id: str) -> list[str]:
    return [d for (d,) in db.query(CollectionDocument.document_id)
            .filter(CollectionDocument.collection_id == collection_id).order_by(CollectionDocument.added_at)]


def documents(db: Session, collection_id: str, caller: str | None) -> list[Document]:
    """The collection's documents (indexed or not), in the order they were added; none if the caller isn't in it.
    2.3: members' documents count while they're members (services/access.py)."""
    from services import access

    if access.find(db, collection_id, caller)[0] is None:
        return []
    ids = document_ids(db, collection_id)
    if not ids:
        return []
    found = {d.id: d for d in db.query(Document).filter(Document.id.in_(ids), access.in_collection(collection_id))}
    return [found[i] for i in ids if i in found]


def clean_name(name: str | None) -> str:
    name = " ".join((name or "").split())
    if not name:
        raise CollectionError("Give the collection a name.")
    if len(name) > MAX_NAME:
        raise CollectionError(f"Keep the name under {MAX_NAME} characters.")
    return name


def add_documents(db: Session, collection: Collection, ids: list[str], owner: str) -> int:
    """Add the owner's (or demo) documents; ids the owner can't see are refused all together. Returns how many were new."""
    from services.demo import visible_to

    ids = list(dict.fromkeys(i for i in ids if isinstance(i, str)))
    visible = {d for (d,) in db.query(Document.id).filter(Document.id.in_(ids), visible_to(owner))} if ids else set()
    if set(ids) - visible:
        raise CollectionError("Some of those documents don't exist or aren't yours.")
    have = set(document_ids(db, collection.id))
    new = [i for i in ids if i not in have]
    if len(have) + len(new) > MAX_DOCUMENTS:
        raise CollectionError(f"A collection holds up to {MAX_DOCUMENTS} documents.")
    base = get_utc_now()
    for k, i in enumerate(new):                # distinct times keep the order they were given in
        db.add(CollectionDocument(collection_id=collection.id, document_id=i, added_at=base + datetime.timedelta(microseconds=k)))
    if new:
        collection.updated_at = get_utc_now()
        db.add(collection)
    return len(new)


def forget_document(db: Session, document_id: str) -> None:
    """A deleted or pruned document leaves every collection, with the comments on it."""
    from services.team import forget_document as forget_comments

    forget_comments(db, document_id)
    db.query(CollectionDocument).filter(CollectionDocument.document_id == document_id).delete(synchronize_session=False)


def delete_collection(db: Session, collection: Collection) -> None:
    from services.team import forget_collection

    db.query(CollectionDocument).filter(CollectionDocument.collection_id == collection.id).delete(synchronize_session=False)
    forget_collection(db, collection.id)     # members, links and comments; pins move to the general notebooks
    db.delete(collection)
