"""
2.1 collections (workspaces): CRUD and membership (services/collections.py, docs/product/PLAN-2.1.md phase A).

    GET    /api/collections                           the caller's collections with document counts
    POST   /api/collections                           {name, description?, document_ids?}
    GET    /api/collections/{id}                      with its documents
    PATCH  /api/collections/{id}                      {name?, description?}
    DELETE /api/collections/{id}                      the documents stay
    POST   /api/collections/{id}/documents            {document_ids}
    DELETE /api/collections/{id}/documents/{doc_id}

Everything is owner-only; another owner's collection is a 404 (never "exists but forbidden").
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from models.database import Collection, CollectionDocument, get_db, utc_iso
from services import collections as C
from services import features

router = APIRouter(prefix="/api/collections", tags=["collections"])


class CollectionIn(BaseModel):
    name: str = Field(max_length=200)
    description: str | None = Field(default=None, max_length=C.MAX_DESCRIPTION)
    document_ids: list[str] = Field(default_factory=list, max_length=C.MAX_DOCUMENTS)


class CollectionPatch(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    description: str | None = Field(default=None, max_length=C.MAX_DESCRIPTION)


class DocumentsIn(BaseModel):
    document_ids: list[str] = Field(min_length=1, max_length=C.MAX_DOCUMENTS)


def _on() -> None:
    if not features.enabled("collections"):
        raise HTTPException(404, "Collections are not available")


def _get(db: Session, collection_id: str, owner: str | None) -> Collection:
    row = C.owned(db, collection_id, owner)
    if row is None:
        raise HTTPException(404, "Collection not found")
    return row


def _brief(row: Collection, count: int) -> dict:
    return {"id": row.id, "name": row.name, "description": row.description or "", "documents": count,
            "created_at": utc_iso(row.created_at), "updated_at": utc_iso(row.updated_at)}


def _full(db: Session, row: Collection, owner: str) -> dict:
    docs = C.documents(db, row.id, owner)
    return {**_brief(row, len(docs)), "document_list": [
        {"id": d.id, "filename": d.filename, "file_type": d.file_type, "status": d.status, "pages": d.page_count,
         "uploaded": utc_iso(d.upload_date)} for d in docs]}


@router.get("")
def list_collections(x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    if not x_client_id:
        return []
    rows = db.query(Collection).filter(Collection.client_id == x_client_id).order_by(Collection.updated_at.desc()).all()
    ids: dict[str, list[str]] = {}
    if rows:
        links = (db.query(CollectionDocument.collection_id, CollectionDocument.document_id)
                 .filter(CollectionDocument.collection_id.in_([r.id for r in rows])).order_by(CollectionDocument.added_at))
        for cid, did in links:
            ids.setdefault(cid, []).append(did)
    # document_ids lets the list draw each collection's file stack from the library it already has
    return [{**_brief(r, len(ids.get(r.id, []))), "document_ids": ids.get(r.id, [])} for r in rows]


@router.post("")
def create_collection(body: CollectionIn, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    if not x_client_id:
        raise HTTPException(400, "Missing visitor id")
    if db.query(Collection).filter(Collection.client_id == x_client_id).count() >= C.MAX_COLLECTIONS:
        raise HTTPException(409, f"You can have up to {C.MAX_COLLECTIONS} collections. Delete one to make room.")
    try:
        row = Collection(client_id=x_client_id, name=C.clean_name(body.name), description=(body.description or "").strip() or None)
        db.add(row)
        db.flush()
        C.add_documents(db, row, body.document_ids, x_client_id)
    except C.CollectionError as e:
        db.rollback()
        raise HTTPException(400, str(e)) from e
    db.commit()
    return _full(db, row, x_client_id)


@router.get("/{collection_id}")
def get_collection(collection_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    return _full(db, _get(db, collection_id, x_client_id), x_client_id)


@router.patch("/{collection_id}")
def update_collection(collection_id: str, body: CollectionPatch, x_client_id: str | None = Header(None),
                      db: Session = Depends(get_db)):
    _on()
    row = _get(db, collection_id, x_client_id)
    try:
        if body.name is not None:
            row.name = C.clean_name(body.name)
        if body.description is not None:
            row.description = body.description.strip() or None
    except C.CollectionError as e:
        raise HTTPException(400, str(e)) from e
    db.commit()
    return _full(db, row, x_client_id)


@router.delete("/{collection_id}")
def delete_collection(collection_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    C.delete_collection(db, _get(db, collection_id, x_client_id))
    db.commit()
    return {"success": True}


@router.post("/{collection_id}/documents")
def add_documents(collection_id: str, body: DocumentsIn, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    row = _get(db, collection_id, x_client_id)
    try:
        added = C.add_documents(db, row, body.document_ids, x_client_id)
    except C.CollectionError as e:
        db.rollback()
        raise HTTPException(400, str(e)) from e
    db.commit()
    return {**_full(db, row, x_client_id), "added": added}


@router.delete("/{collection_id}/documents/{doc_id}")
def remove_document(collection_id: str, doc_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    _on()
    row = _get(db, collection_id, x_client_id)
    n = db.query(CollectionDocument).filter(CollectionDocument.collection_id == row.id,
                                            CollectionDocument.document_id == doc_id).delete(synchronize_session=False)
    if not n:
        raise HTTPException(404, "That document isn't in this collection")
    row.updated_at = C.get_utc_now()
    db.commit()
    return _full(db, row, x_client_id)


@router.get("/{collection_id}/map")
def get_map(collection_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """2.1 E: the collection's concept map from its documents' maps (none are started)."""
    return _map(collection_id, x_client_id, db, start=False)


@router.post("/{collection_id}/map")
def make_map(collection_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """Start the documents' maps that are missing (or failed), then return what is ready."""
    return _map(collection_id, x_client_id, db, start=True)


def _map(collection_id: str, owner: str | None, db: Session, start: bool) -> dict:
    from services import collection_map

    _on()
    if not features.enabled("concept_map"):
        raise HTTPException(404, "Not found")
    _get(db, collection_id, owner)
    return collection_map.collect(db, collection_id, owner, start)

