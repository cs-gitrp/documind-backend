import json
import logging
import os
import uuid
from typing import Literal

import httpx
from fastapi import (
    APIRouter,
    Depends,
    File,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config import INDEX_DIR, UPLOAD_DIR
from models.database import Document, get_db, utc_iso
from services import (  # some modules register their feature flags at startup
    features,
    image_docs,
    links,
    page_vision,
    privacy,
    queue,
    safe_parse,
)

features.register("url_import", default=True)      # D5: the web app shows "Import from a link" only when on
from services.access import readable_by
from services.demo import is_demo, visible_to
from services.ingestion import NoTextError, run_ingestion
from services.limits import check_and_count

logger = logging.getLogger(__name__)
features.register("viewer", default=True)   # S2: passage + page endpoints below; the web app shows "View on page" only when on

router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED_TYPES = {"pdf": "pdf", "docx": "docx", "txt": "txt"}

class RenameRequest(BaseModel):
    filename: str

MAX_FILE_MB = 25            # per upload
MAX_LIBRARY_MB = 100        # per visitor (the Settings storage meter shows the same cap)


def _client_ip(request: Request) -> str | None:
    return request.client.host if request.client else None


@router.patch("/{doc_id}")
def rename_document(
    doc_id: str,
    data: RenameRequest,
    x_client_id: str | None = Header(None),
    db: Session = Depends(get_db)
):
    # Only the owner may rename; shared demo documents can't be renamed by anyone.
    doc = db.query(Document).filter(
        Document.id == doc_id, Document.client_id == x_client_id
    ).first() if x_client_id else None

    if not doc:
        raise HTTPException(404, "Document not found")

    doc.filename = data.filename

    db.commit()

    return {
        "success": True
    }
    
class ImportPage(BaseModel):
    text: str
    start_s: float | None = None          # YouTube: where this part of the transcript starts, in seconds


class ImportText(BaseModel):
    title: str
    url: str | None = None
    kind: Literal["page", "youtube"] = "page"
    pages: list[ImportPage]


MAX_IMPORT_PAGES = 2000


@router.post("/import-text")
def import_text(body: ImportText, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """
    D4: text the browser extension captured from the page the user is on (readable article text, or a YouTube
    video's transcript in timed parts). The browser already has the content, so nothing is fetched here: pages that
    need a login or JavaScript work, and YouTube isn't asked from a cloud IP. Pages are kept (a form feed separates
    them in the stored .txt) so citations point at the right part; for a video each part keeps its start time.
    """
    check_and_count("upload", x_client_id, _client_ip(request))
    pages = [" ".join(p.text.split()) if body.kind == "youtube" else p.text.replace("\f", " ").strip() for p in body.pages]
    keep = [i for i, t in enumerate(pages) if t]
    if not keep or len(body.pages) > MAX_IMPORT_PAGES:
        raise HTTPException(400, "Nothing readable was captured from this page." if not keep else "That page is too long to import.")
    pages = [pages[i] for i in keep]
    data = "\f".join(pages).encode("utf-8")
    if len(" ".join(pages).split()) < 20:
        raise HTTPException(400, "Too little text was captured from this page to answer questions about it.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"That page is larger than {MAX_FILE_MB} MB.")
    used = sum(d.file_size or 0 for d in db.query(Document).filter(Document.client_id == x_client_id).all()) if x_client_id else 0
    if used + len(data) > MAX_LIBRARY_MB * 1024 * 1024:
        raise HTTPException(413, f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document to make room.")
    url = body.url.strip() if body.url and body.url.strip().lower().startswith(("http://", "https://")) else None
    report = None
    if body.kind == "youtube":
        starts = [body.pages[i].start_s for i in keep]
        if any(s is None or s < 0 for s in starts):
            raise HTTPException(400, "Every transcript part needs its start time.")
        report = json.dumps({"source": "youtube", "timestamps": [round(float(s), 1) for s in starts]})
    from services import url_import

    name = url_import.filename_for(body.title.strip()[:200] or "Captured page", "txt")
    doc_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{doc_id}.txt")
    with open(save_path, "wb") as f:
        f.write(data)
    db.add(Document(id=doc_id, filename=name, file_type="txt", file_size=len(data), status="processing",
                    client_id=x_client_id, source_url=url, ingest_report=report))
    db.commit()
    queue.enqueue("ingest", doc_id, client_id=x_client_id, priority=queue.PRIORITY_UPLOAD, payload={"path": save_path, "ext": "txt"})
    return {"id": doc_id, "filename": name, "status": "processing", "source_url": url, "pages": len(pages)}


class ImportUrl(BaseModel):
    url: str


@router.post("/import-url")
def import_url(body: ImportUrl, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """
    D5: a web page or PDF link becomes a document. Fetched with the SSRF guard (services/url_import.py); a page
    is reduced to its main text and stored as .txt, a PDF link is stored as a PDF (so scans get OCR). Then the
    same queue as an upload. Counts as an upload for the limits.
    """
    from services import url_import

    url = body.url.strip()
    if not url or len(url) > 2000:
        raise HTTPException(400, "Paste a full web address (https://...).")
    check_and_count("upload", x_client_id, _client_ip(request))
    try:
        fetched = url_import.fetch(url)
        if fetched.content_type == "pdf":
            ext, data = "pdf", fetched.body
            name = url_import.filename_for(fetched.url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".pdf") or "Imported PDF", "pdf")
        else:
            title, text = url_import.extract(fetched)
            ext, data, name = "txt", f"{title}\n\n{text}".encode("utf-8"), url_import.filename_for(title, "txt")
    except url_import.ImportRefused as e:
        raise HTTPException(400, str(e)) from e
    except httpx.HTTPError as e:
        raise HTTPException(400, "That site couldn't be reached right now.") from e
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"That page is larger than {MAX_FILE_MB} MB.")
    used = sum(d.file_size or 0 for d in db.query(Document).filter(Document.client_id == x_client_id).all()) if x_client_id else 0
    if used + len(data) > MAX_LIBRARY_MB * 1024 * 1024:
        raise HTTPException(413, f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document to make room.")
    doc_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{doc_id}.{ext}")
    with open(save_path, "wb") as f:
        f.write(data)
    db.add(Document(id=doc_id, filename=name, file_type=ext, file_size=len(data), status="processing",
                    client_id=x_client_id, source_url=fetched.url))
    db.commit()
    queue.enqueue("ingest", doc_id, client_id=x_client_id, priority=queue.PRIORITY_UPLOAD, payload={"path": save_path, "ext": ext})
    return {"id": doc_id, "filename": name, "status": "processing", "source_url": fetched.url}


features.register("drive_import", default=True)    # D6: the web app also needs its Google keys to show it


class ImportDrive(BaseModel):
    file_id: str
    access_token: str


@router.post("/import-drive")
def import_drive(body: ImportDrive, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """
    D6: a file picked in the Google Picker. The web app's short-lived `drive.file` token is used here once to
    download it (Google Docs and Slides exported as PDF) and is never stored. Then the same queue as an upload.
    """
    from services import drive_import

    check_and_count("upload", x_client_id, _client_ip(request))
    used = sum(d.file_size or 0 for d in db.query(Document).filter(Document.client_id == x_client_id).all()) if x_client_id else 0
    room = MAX_LIBRARY_MB * 1024 * 1024 - used
    if room <= 0:
        raise HTTPException(413, f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document to make room.")
    try:
        picked = drive_import.fetch(body.file_id.strip(), body.access_token.strip(), MAX_FILE_MB * 1024 * 1024)
    except drive_import.DriveRefused as e:
        raise HTTPException(400, str(e)) from e
    except httpx.HTTPError as e:
        raise HTTPException(502, "Google Drive couldn't be reached right now. Try again in a minute.") from e
    if len(picked.data) > room:
        raise HTTPException(413, f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document to make room.")
    doc_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{doc_id}.{picked.ext}")
    with open(save_path, "wb") as f:
        f.write(picked.data)
    db.add(Document(id=doc_id, filename=picked.name, file_type=picked.ext, file_size=len(picked.data),
                    status="processing", client_id=x_client_id, source_url=picked.link))
    db.commit()
    queue.enqueue("ingest", doc_id, client_id=x_client_id, priority=queue.PRIORITY_UPLOAD,
                  payload={"path": save_path, "ext": picked.ext})
    return {"id": doc_id, "filename": picked.name, "status": "processing", "source_url": picked.link}


features.register("dropbox_import", default=True)  # the web app also needs its Dropbox app key to show it


class ImportDropbox(BaseModel):
    url: str
    name: str


@router.post("/import-dropbox")
def import_dropbox(body: ImportDropbox, request: Request, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """
    A file picked in the Dropbox Chooser: its temporary direct link is downloaded once (services/dropbox_import.py).
    DocuMind holds no Dropbox sign-in. Then the same queue as an upload.
    """
    from services import dropbox_import

    check_and_count("upload", x_client_id, _client_ip(request))
    used = sum(d.file_size or 0 for d in db.query(Document).filter(Document.client_id == x_client_id).all()) if x_client_id else 0
    room = MAX_LIBRARY_MB * 1024 * 1024 - used
    if room <= 0:
        raise HTTPException(413, f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document to make room.")
    try:
        picked = dropbox_import.fetch(body.url.strip(), body.name.strip(), MAX_FILE_MB * 1024 * 1024)
    except dropbox_import.DropboxRefused as e:
        raise HTTPException(400, str(e)) from e
    except httpx.HTTPError as e:
        raise HTTPException(502, "Dropbox couldn't be reached right now. Try again in a minute.") from e
    if len(picked.data) > room:
        raise HTTPException(413, f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document to make room.")
    doc_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{doc_id}.{picked.ext}")
    with open(save_path, "wb") as f:
        f.write(picked.data)
    db.add(Document(id=doc_id, filename=picked.name, file_type=picked.ext, file_size=len(picked.data),
                    status="processing", client_id=x_client_id, origin="dropbox"))
    db.commit()
    queue.enqueue("ingest", doc_id, client_id=x_client_id, priority=queue.PRIORITY_UPLOAD,
                  payload={"path": save_path, "ext": picked.ext})
    return {"id": doc_id, "filename": picked.name, "status": "processing", "origin": "dropbox"}


@router.post("/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    x_client_id: str | None = Header(None),
    db: Session = Depends(get_db)
):
    ext = file.filename.split(".")[-1].lower()
    image = ext in image_docs.IMAGE_TYPES and features.enabled("image_docs")
    if ext not in ALLOWED_TYPES and not image:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    data = await file.read(MAX_FILE_MB * 1024 * 1024 + 1)
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_FILE_MB} MB.")
    used = sum(d.file_size or 0 for d in db.query(Document).filter(Document.client_id == x_client_id).all()) if x_client_id else 0
    if used + len(data) > MAX_LIBRARY_MB * 1024 * 1024:
        raise HTTPException(413, f"Your library is limited to {MAX_LIBRARY_MB} MB. Delete a document to make room.")
    db.commit()                    # release this read's connection before the limits take one
    check_and_count("upload", x_client_id, _client_ip(request))

    doc_id = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{doc_id}.{ext}")

    with open(save_path, "wb") as f:
        f.write(data)
    if image:
        # a picture becomes a one-page PDF (in the limited child process): OCR, the viewer and downloads then treat
        # it like a scanned page, and its AI description is added while it's indexed (services/image_docs.py)
        pdf_path = os.path.join(UPLOAD_DIR, f"{doc_id}.pdf")
        try:
            image_docs.convert_upload(save_path, pdf_path)
        except safe_parse.FileRefused as e:
            raise HTTPException(400, str(e)) from e
        save_path, ext = pdf_path, "pdf"

    doc = Document(
        id=doc_id,
        filename=file.filename,
        file_type=ext,
        file_size=os.path.getsize(save_path),
        status="processing",
        client_id=x_client_id,
        origin="image" if image else None,
    )
    db.add(doc)
    db.commit()

    # R5: indexing (and OCR) runs through the bounded, persistent job queue: an upload someone waits for goes
    # first, and a restart resumes it instead of failing it.
    queue.enqueue("ingest", doc_id, client_id=x_client_id, priority=queue.PRIORITY_UPLOAD,
                  payload={"path": save_path, "ext": ext})
    return {"id": doc_id, "filename": file.filename, "status": "processing"}

def _start_privacy(db, doc) -> None:
    """The personal-data scan, after indexing, in the background (services/privacy.py)."""
    from services import artifacts, jobs

    try:
        with jobs.background():
            artifacts.request(db, doc, "privacy", {}, client_id=doc.client_id)
    except artifacts.ArtifactError as e:
        logger.info("privacy scan not started for %s: %s", doc.id, e)


def _start_brief(db, doc) -> None:
    """S1: queue the document's brief right after indexing, so it's ready when the reader opens it."""
    from services import artifacts, jobs

    try:
        with jobs.background():                    # nobody is waiting for it yet: after uploads and asked-for views
            artifacts.request(db, doc, "brief", {}, client_id=doc.client_id)
    except artifacts.ArtifactError as e:       # feature off or today's background quota spent: made on demand later
        logger.info("brief not started for %s: %s", doc.id, e)


@queue.handler("ingest")
def _ingest_job(job) -> None:
    import json as _json

    p = _json.loads(job.payload or "{}")
    process_document(job.ref, p["path"], p["ext"])


@queue.handler("vision")
def _vision_job(job) -> None:
    p = json.loads(job.payload or "{}")
    try:
        result = page_vision.enrich(job.ref, p["path"], p.get("kinds") or [])
    except Exception:  # noqa: BLE001 — the text index stays; the document never fails because of this step
        logger.exception("vision step failed for %s", job.ref)
        result = {"status": "failed"}
    from models.database import SessionLocal

    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == job.ref).first()
        if doc:
            report = json.loads(doc.ingest_report) if doc.ingest_report else {}
            report["vision"] = result
            doc.ingest_report = json.dumps(report)
            if result.get("total_chunks"):
                doc.chunk_count = result["total_chunks"]
            db.commit()
    finally:
        db.close()


def process_document(doc_id: str, file_path: str, file_type: str):
    from models.database import SessionLocal
    db = SessionLocal()
    try:
        from services import rag_settings

        owner = db.query(Document.client_id).filter(Document.id == doc_id).scalar()
        settings = rag_settings.effective(db, owner)        # the uploader's own chunking settings
        db.commit()                                          # end the read: indexing takes a while
        chunk_size, chunk_overlap = settings["chunk_size"], settings["chunk_overlap"]

        def progress(message: str) -> None:
            # U1: OCR takes seconds per page; the library shows where it is.
            d = db.query(Document).filter(Document.id == doc_id).first()
            if d:
                d.progress = message
                db.commit()

        origin = db.query(Document.origin).filter(Document.id == doc_id).scalar()
        db.commit()
        description = None
        if origin == "image" and features.enabled("image_docs"):
            progress("Looking at the picture")
            description = image_docs.describe(file_path)
        try:
            result = run_ingestion(file_path, file_type, doc_id, chunk_size, chunk_overlap, progress=progress)
        except NoTextError:
            if not description:
                raise
            # a picture with no readable words: its description is what can be searched (marked as AI-written)
            from services.ingestion import index_text_only

            result = index_text_only(doc_id, [{"page": 1, "text": image_docs.passage(description)}], chunk_size,
                                     chunk_overlap, kind="figure")
            description = None
        if description:
            from services.page_vision import add_chunks

            result["chunk_count"] = add_chunks(doc_id, [{"text": image_docs.passage(description), "page": 1, "kind": "figure"}])

        doc = db.query(Document).filter(Document.id == doc_id).first()
        doc.status = "indexed"
        doc.page_count = result["page_count"]
        doc.chunk_count = result["chunk_count"]
        doc.faiss_index_path = result["index_path"]
        doc.summary = result["summary"]
        doc.progress = None
        lang = result.get("language")
        doc.language = lang if lang not in (None, "en", "und") else None
        if result.get("report"):
            doc.ingest_report = json.dumps(result["report"])
            doc.file_size = os.path.getsize(file_path)     # the OCR text layer changes the stored file
        db.commit()
        _start_brief(db, doc)
        _start_privacy(db, doc)
        if file_type == "pdf" and origin != "image":
            # U1: tables and charts read from page images on the GPU, after the text index is usable.
            queue.enqueue("vision", doc_id, client_id=doc.client_id, priority=queue.PRIORITY_BACKGROUND,
                          payload={"path": file_path, "kinds": (result.get("report") or {}).get("kinds") or []})
    except Exception as e:
        logger.exception("indexing failed for %s", doc_id)
        db.rollback()
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if doc:
            doc.status = "failed"
            doc.progress = None
            reason = str(e) if isinstance(e, NoTextError) else "This document could not be read."
            doc.ingest_report = json.dumps({"error": reason})
            db.commit()
    finally:
        db.close()

def _privacy_summaries(db, ids: list[str]) -> dict:
    """{doc_id: {total, counts}} for finished personal-data scans (one query for the whole library)."""
    from models.database import DocArtifact

    if not ids:
        return {}
    out = {}
    for row in (db.query(DocArtifact).filter(DocArtifact.doc_id.in_(ids), DocArtifact.kind == "privacy",
                                             DocArtifact.status == "ready").order_by(DocArtifact.created_at).all()):
        try:
            p = json.loads(row.payload or "{}")
        except ValueError:
            continue
        out[row.doc_id] = {"total": p.get("total", 0), "counts": p.get("counts", {}), "artifact_id": row.id}
    return out


@router.get("/{doc_id}/redacted")
def redacted_copy(doc_id: str, kinds: str = "", x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """A copy with the chosen kinds of personal data removed (all found kinds when none are given)."""
    from fastapi.responses import Response

    from models.database import DocArtifact

    doc = db.query(Document).filter(Document.id == doc_id, visible_to(x_client_id)).first()
    if not doc:
        raise HTTPException(404, "Document not found")
    row = (db.query(DocArtifact).filter(DocArtifact.doc_id == doc_id, DocArtifact.kind == "privacy", DocArtifact.status == "ready")
           .order_by(DocArtifact.created_at.desc()).first())
    if not row:
        raise HTTPException(409, "The personal-data scan hasn't finished yet.")
    wanted = {k for k in kinds.split(",") if k} or set(privacy.KINDS)
    items = [it for it in json.loads(row.payload).get("items", []) if it["kind"] in wanted]
    path = os.path.join(UPLOAD_DIR, f"{doc.id}.{doc.file_type}")
    db.commit()
    stem = os.path.splitext(doc.filename)[0]
    if doc.file_type == "pdf":
        data = privacy.redact_pdf(path, items)
        return Response(data, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{stem} (redacted).pdf"'})
    if doc.file_type == "docx":
        from docx import Document as DocxDocument

        text = "\n".join(p.text for p in DocxDocument(path).paragraphs)
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    return Response(privacy.redact_text(text, items), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{stem} (redacted).txt"'})


def _report_fields(d: Document) -> dict:
    """U1: how many pages were read by OCR, or why indexing failed."""
    try:
        r = json.loads(d.ingest_report) if d.ingest_report else {}
    except ValueError:
        r = {}
    out = {}
    if r.get("ocr_pages"):
        out["ocr_pages"] = r["ocr_pages"]
    if r.get("skipped_pages"):
        out["ocr_skipped_pages"] = r["skipped_pages"]
    if r.get("error"):
        out["error"] = r["error"]
    if r.get("source") == "youtube" and r.get("timestamps"):
        out["media"] = {"kind": "youtube", "timestamps": r["timestamps"]}     # D4: page n starts at timestamps[n-1] s
    return out


@router.get("/")
def list_documents(x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    # The caller's own documents, newest first, then the shared read-only demo documents.
    docs = db.query(Document).filter(visible_to(x_client_id)).order_by(Document.upload_date.desc()).all()
    docs.sort(key=is_demo)
    scans = _privacy_summaries(db, [d.id for d in docs if not is_demo(d)])
    return [
        {
            "id": d.id, "filename": d.filename, "file_type": d.file_type,
            "file_size": d.file_size, "page_count": d.page_count,
            "chunk_count": d.chunk_count, "status": d.status,
            "summary": d.summary, "demo": is_demo(d), "progress": d.progress,
            # R5: place in line for indexing (0 = running, 1 = next, n = n-1 start first); only while processing
            "queue_position": queue.position(d.id) if d.status == "processing" else None,
            "source_url": d.source_url,
            "origin": d.origin,
            "previous_id": d.previous_id,     # 2.1: the version this one replaces
            "language": d.language,                    # set only when not English (services/multilingual.py)
            "privacy": scans.get(d.id),                  # personal data found: {total, counts} (services/privacy.py)
            **_report_fields(d),
            "upload_date": utc_iso(d.upload_date),
            "download_token": links.sign(d.id),       # the original file opens with this, for 24 h (services/links.py)
        } for d in docs
    ]

@router.delete("/{doc_id}")
def delete_document(doc_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id, Document.client_id == x_client_id).first()
    if not doc:
        raise HTTPException(404, "Document not found")

    # Delete uploaded file
    for ext in ["pdf", "docx", "txt"]:
        path = os.path.join(UPLOAD_DIR, f"{doc_id}.{ext}")
        if os.path.exists(path):
            os.remove(path)

    # Delete FAISS index
    for suffix in [".index", "_meta.json"]:
        path = os.path.join(INDEX_DIR, f"{doc_id}{suffix}")
        if os.path.exists(path):
            os.remove(path)

    from services import index_cache
    from services.answer_cache import forget
    from services.artifacts import delete_for_doc

    delete_for_doc(db, doc_id)
    forget(doc_id)                     # C3: cached answers about a deleted document go with it
    index_cache.forget(doc_id)
    from services.collections import forget_document

    forget_document(db, doc_id)        # 2.1: it leaves every collection
    from services.versions import forget as leave_versions

    leave_versions(db, doc_id)         # 2.1: and its version chain (the versions either side are joined)
    from services import distill

    distill.forget(db, "source", [doc_id])   # and out of every future training set
    db.delete(doc)
    db.commit()
    distill.flush_soon()
    return {"success": True}

@router.get("/{doc_id}/chunks/{chunk_id}")
def get_chunk(doc_id: str, chunk_id: int, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """S2: one passage in full (sources carry 300 characters), with its page and character span."""
    from services import safe_parse, sources

    if not db.query(Document).filter(Document.id == doc_id, readable_by(x_client_id)).first():
        raise HTTPException(404, "Document not found")
    db.commit()                    # release the connection: reading the file can take a while
    try:
        return sources.chunk(doc_id, chunk_id)
    except (FileNotFoundError, IndexError) as e:
        raise HTTPException(404, "Passage not found") from e
    except safe_parse.FileRefused as e:
        raise HTTPException(422, str(e)) from e


@router.get("/{doc_id}/pages/{page}/text")
def get_page_text(doc_id: str, page: int, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """S2: a page's extracted text, for the TXT/DOCX source view (PDFs render the real page instead)."""
    from services import safe_parse, sources

    if not db.query(Document).filter(Document.id == doc_id, readable_by(x_client_id)).first():
        raise HTTPException(404, "Document not found")
    db.commit()                    # release the connection: reading the file can take a while
    try:
        text = sources.pages(doc_id).get(page)
    except FileNotFoundError as e:
        raise HTTPException(404, "File not found") from e
    except safe_parse.FileRefused as e:
        raise HTTPException(422, str(e)) from e
    if text is None:
        raise HTTPException(404, "Page not found")
    return {"page": page, "text": text}


@router.get("/{doc_id}/download")
def download_document(doc_id: str, inline: bool = False, t: str | None = None,
                      x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    # Opened as a plain link (new tab, the PDF viewer), so usually no client header: the signed token from the
    # document list (services/links.py) proves the caller was shown this document. A bare id opens nothing.
    doc = db.query(Document).filter(Document.id == doc_id, readable_by(x_client_id)).first() if x_client_id else None
    if doc is None:
        if not links.valid(doc_id, t):
            raise HTTPException(403, "This link has expired or isn't valid. Open the document again from your library.")
        doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(404, "Document not found")
        
    file_path = os.path.join(UPLOAD_DIR, f"{doc_id}.{doc.file_type}")
    if not os.path.exists(file_path):
        raise HTTPException(404, "File not found on disk")
        
    file_type = doc.file_type.lower()

    # 1. Handle TXT files with clear charset formatting for inline rendering
    if file_type == "txt":
        content_type = "text/plain; charset=utf-8"
    elif file_type == "pdf":
        content_type = "application/pdf"
    else:
        content_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

    # 2. Block direct DOCX inline tabs to prevent browser-enforced downloads
    if inline and file_type == "docx":
        from fastapi.responses import HTMLResponse
        return HTMLResponse(
            content=f"""
            <html>
                <body style="font-family:sans-serif; display:flex; align-items:center; justify-content:center; height:100vh; background:#0F172A; color:#F8FAFC;">
                    <div style="text-align:center; max-width:400px; padding:2rem; border:1px solid #334155; rounded:12px; background:#1E293B;">
                        <h3 style="margin-bottom:0.5rem;">DOCX Inline Preview</h3>
                        <p style="font-size:0.875rem; color:#94A3B8; margin-bottom:1.5rem;">Browsers cannot view Word files natively. Use the chat panel to query its content, or download it directly.</p>
                        <a href="/api/documents/{doc_id}/download" style="text-decoration:none; background:#2563EB; color:white; padding:0.5rem 1rem; border-radius:6px; font-size:0.875rem;">Download Original</a>
                    </div>
                </body>
            </html>
            """
        )

    if inline:
        return FileResponse(path=file_path, media_type=content_type)
        
    return FileResponse(path=file_path, filename=doc.filename, media_type=content_type)