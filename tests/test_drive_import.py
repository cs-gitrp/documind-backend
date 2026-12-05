"""D6 import from Google Drive: what is downloaded or exported, what is refused, and that the token is used only here."""

import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import drive_import

init_db()
client = TestClient(app)
FILE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
PDF = b"%PDF-1.4\n" + b"x" * 500


def drive(meta: dict, body: bytes = PDF, status: int = 200, seen: list | None = None):
    """A fake googleapis.com: metadata for GET /files/{id}, the bytes for alt=media or /export."""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        assert request.url.host == "www.googleapis.com"
        assert request.headers["authorization"] == "Bearer tok-123"
        if status != 200:
            return httpx.Response(status)
        path = request.url.path
        if path.endswith("/export") or request.url.params.get("alt") == "media":
            return httpx.Response(200, content=body)
        return httpx.Response(200, json={"id": FILE_ID, **meta})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_a_pdf_is_downloaded_as_it_is():
    seen: list = []
    got = drive_import.fetch(FILE_ID, "tok-123", 10_000,
                             drive({"name": "Lease.pdf", "mimeType": "application/pdf", "size": str(len(PDF)),
                                    "webViewLink": "https://drive.google.com/file/d/x/view"}, seen=seen))
    assert (got.name, got.ext, got.data) == ("Lease.pdf", "pdf", PDF)
    assert got.link == "https://drive.google.com/file/d/x/view"
    assert [r.url.params.get("alt") for r in seen] == [None, "media"]        # metadata, then the file: nothing else


def test_google_docs_and_slides_are_exported_as_pdf():
    for mime in ("application/vnd.google-apps.document", "application/vnd.google-apps.presentation"):
        seen: list = []
        got = drive_import.fetch(FILE_ID, "tok-123", 10_000, drive({"name": "Plan", "mimeType": mime}, seen=seen))
        assert got.ext == "pdf" and got.name == "Plan.pdf"
        assert seen[1].url.path.endswith("/export") and seen[1].url.params["mimeType"] == "application/pdf"


def test_word_and_text_keep_their_type():
    docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    assert drive_import.fetch(FILE_ID, "tok-123", 10_000, drive({"name": "CV.docx", "mimeType": docx})).ext == "docx"
    got = drive_import.fetch(FILE_ID, "tok-123", 10_000, drive({"name": "notes.md", "mimeType": "text/markdown"}, b"hi"))
    assert (got.ext, got.name) == ("txt", "notes.txt")


@pytest.mark.parametrize("mime, words", [
    ("application/vnd.google-apps.spreadsheet", "Google Sheets files"),
    ("application/vnd.google-apps.folder", "Folders"),
    ("image/png", "Image files"),
])
def test_other_types_are_refused_with_what_to_pick_instead(mime, words):
    with pytest.raises(drive_import.DriveRefused) as e:
        drive_import.fetch(FILE_ID, "tok-123", 10_000, drive({"name": "x", "mimeType": mime}))
    assert words in str(e.value) and "Google Doc" in str(e.value)


def test_size_is_capped_before_and_while_downloading():
    with pytest.raises(drive_import.DriveRefused, match="larger than"):
        drive_import.fetch(FILE_ID, "tok-123", 100, drive({"name": "big.pdf", "mimeType": "application/pdf",
                                                           "size": "999999"}))
    with pytest.raises(drive_import.DriveRefused, match="larger than"):      # exports have no size up front
        drive_import.fetch(FILE_ID, "tok-123", 100, drive({"name": "Doc", "mimeType": "application/vnd.google-apps.document"}))


@pytest.mark.parametrize("status, words", [(401, "Pick it again"), (404, "wasn't found"), (500, "Try again")])
def test_google_errors_become_readable_reasons(status, words):
    with pytest.raises(drive_import.DriveRefused, match=words):
        drive_import.fetch(FILE_ID, "tok-123", 10_000, drive({}, status=status))


def test_ids_and_tokens_are_checked_before_anything_is_fetched():
    for bad_id in ("../../etc", "a", "x" * 300, "abc def ghij"):
        with pytest.raises(drive_import.DriveRefused):
            drive_import.fetch(bad_id, "tok-123", 10_000, drive({}))
    with pytest.raises(drive_import.DriveRefused):
        drive_import.fetch(FILE_ID, "tok with space", 10_000, drive({}))


def test_the_endpoint_imports_into_the_callers_library(monkeypatch):
    owner = str(uuid.uuid4())
    real = drive_import.fetch
    monkeypatch.setattr(drive_import, "fetch", lambda fid, tok, cap: real(fid, tok, cap, drive(
        {"name": "Handbook", "mimeType": "application/vnd.google-apps.document"})))
    monkeypatch.setattr("routers.documents.queue.enqueue", lambda *a, **k: None)   # no indexing in this test
    r = client.post("/api/documents/import-drive", headers={"X-Client-Id": owner},
                    json={"file_id": FILE_ID, "access_token": "tok-123"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["filename"] == "Handbook.pdf" and body["source_url"].startswith("https://drive.google.com/")
    db = SessionLocal()
    try:
        doc = db.get(Document, body["id"])
        assert doc.client_id == owner and doc.file_type == "pdf"
        assert "tok-123" not in repr(doc.__dict__)                                # the token is never stored
    finally:
        db.close()


def test_the_endpoint_explains_a_refusal(monkeypatch):
    monkeypatch.setattr(drive_import, "fetch", lambda *a: (_ for _ in ()).throw(drive_import.DriveRefused("nope")))
    r = client.post("/api/documents/import-drive", headers={"X-Client-Id": str(uuid.uuid4())},
                    json={"file_id": FILE_ID, "access_token": "t"})
    assert r.status_code == 400 and r.json()["detail"] == "nope"
    assert client.get("/api/features").json()["features"]["drive_import"] is True
