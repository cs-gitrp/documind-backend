"""Import from Dropbox: only Dropbox's content host is fetched, types come from the name, and the origin is kept."""

import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import dropbox_import

init_db()
client = TestClient(app)
LINK = "https://dl.dropboxusercontent.com/1/view/abc123/Lease%20agreement.pdf"
PDF = b"%PDF-1.4\n" + b"x" * 400


def dropbox(body: bytes = PDF, status: int = 200, redirect_to: str | None = None, seen: list | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url))
        if redirect_to and "redirected" not in str(request.url):
            return httpx.Response(302, headers={"location": redirect_to})
        return httpx.Response(status, content=body if status == 200 else b"")

    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)


def test_a_picked_pdf_is_downloaded_once():
    seen: list = []
    got = dropbox_import.fetch(LINK, "Lease agreement.pdf", 10_000, dropbox(seen=seen))
    assert (got.name, got.ext, got.data) == ("Lease agreement.pdf", "pdf", PDF)
    assert seen == [LINK]


def test_types_come_from_the_name():
    assert dropbox_import.fetch(LINK, "CV.DOCX", 10_000, dropbox(b"PK..")).ext == "docx"
    got = dropbox_import.fetch(LINK, "notes.md", 10_000, dropbox(b"# hi"))
    assert (got.ext, got.name) == ("txt", "notes.txt")
    for name in ("photo.png", "sheet.xlsx", "no-extension"):
        with pytest.raises(dropbox_import.DropboxRefused, match="PDF, Word"):
            dropbox_import.fetch(LINK, name, 10_000, dropbox())


@pytest.mark.parametrize("url", [
    "http://dl.dropboxusercontent.com/x.pdf",                  # not https
    "https://example.com/x.pdf",                               # not Dropbox
    "https://dl.dropboxusercontent.com.evil.example/x.pdf",    # look-alike host
    "https://user@dl.dropboxusercontent.com/x.pdf",            # credentials
    "https://dl.dropboxusercontent.com:8443/x.pdf",            # odd port
    "https://169.254.169.254/latest/meta-data",                # metadata address
    "",
])
def test_only_dropbox_content_links_are_fetched(url):
    seen: list = []
    with pytest.raises(dropbox_import.DropboxRefused, match="isn't a Dropbox file link"):
        dropbox_import.fetch(url, "a.pdf", 10_000, dropbox(seen=seen))
    assert seen == []


def test_redirects_stay_on_dropbox():
    ok = dropbox_import.fetch(LINK, "a.pdf", 10_000,
                              dropbox(redirect_to="https://uc123.dl.dropboxusercontent.com/redirected/a.pdf"))
    assert ok.data == PDF
    with pytest.raises(dropbox_import.DropboxRefused, match="somewhere unexpected"):
        dropbox_import.fetch(LINK, "a.pdf", 10_000, dropbox(redirect_to="http://127.0.0.1:8000/redirected"))


def test_expired_links_large_files_and_empty_files_are_explained():
    with pytest.raises(dropbox_import.DropboxRefused, match="expired"):
        dropbox_import.fetch(LINK, "a.pdf", 10_000, dropbox(status=410))
    with pytest.raises(dropbox_import.DropboxRefused, match="larger than"):
        dropbox_import.fetch(LINK, "a.pdf", 100, dropbox())
    with pytest.raises(dropbox_import.DropboxRefused, match="empty"):
        dropbox_import.fetch(LINK, "a.pdf", 10_000, dropbox(b""))


def test_the_endpoint_imports_and_remembers_it_came_from_dropbox(monkeypatch):
    owner = str(uuid.uuid4())
    real = dropbox_import.fetch
    monkeypatch.setattr(dropbox_import, "fetch", lambda url, name, cap: real(url, name, cap, dropbox()))
    monkeypatch.setattr("routers.documents.queue.enqueue", lambda *a, **k: None)
    r = client.post("/api/documents/import-dropbox", headers={"X-Client-Id": owner},
                    json={"url": LINK, "name": "Lease agreement.pdf"})
    assert r.status_code == 200, r.text
    assert r.json()["filename"] == "Lease agreement.pdf" and r.json()["origin"] == "dropbox"
    listed = [d for d in client.get("/api/documents/", headers={"X-Client-Id": owner}).json() if d["id"] == r.json()["id"]]
    assert listed[0]["origin"] == "dropbox" and listed[0]["source_url"] is None   # the temporary link isn't kept
    db = SessionLocal()
    try:
        assert db.get(Document, r.json()["id"]).client_id == owner
    finally:
        db.close()
    assert client.get("/api/features").json()["features"]["dropbox_import"] is True


def test_the_endpoint_explains_a_refusal():
    r = client.post("/api/documents/import-dropbox", headers={"X-Client-Id": str(uuid.uuid4())},
                    json={"url": "https://example.com/a.pdf", "name": "a.pdf"})
    assert r.status_code == 400 and "Dropbox file link" in r.json()["detail"]
