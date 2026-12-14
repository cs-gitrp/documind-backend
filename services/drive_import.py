"""
D6 import from Google Drive (TRD §6 D6).

The web app opens the Google Picker with an OAuth token for the `drive.file` scope, which reaches only the files
the user picks. It then sends the picked file's id and that short-lived token here once. The token is used for at
most two requests to googleapis.com, the metadata and then the content, and is never stored or logged.

  * PDF, Word (.docx) and plain-text files are downloaded as they are.
  * Google Docs and Google Slides are exported as PDF, so pages and headings survive and OCR isn't needed.
  * Anything else is refused with a readable reason (a Sheet, an image, a folder, a shortcut).
  * Size: refused from the metadata when it's over the cap, and counted again while streaming, because Google
    files have no size until exported.

Only googleapis.com is contacted and the file id is checked against Drive's alphabet, so no SSRF guard is needed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

API = "https://www.googleapis.com/drive/v3/files"
TIMEOUT = httpx.Timeout(20.0, connect=10.0)
_FILE_ID = re.compile(r"^[A-Za-z0-9_-]{10,200}$")

# Drive mime type -> (how to get it, stored extension)
DIRECT = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "text/plain": "txt",
    "text/markdown": "txt",
}
EXPORT_PDF = {
    "application/vnd.google-apps.document": "Google Doc",
    "application/vnd.google-apps.presentation": "Google Slides",
}
NAMES = {
    "application/vnd.google-apps.spreadsheet": "Google Sheets files",
    "application/vnd.google-apps.folder": "Folders",
    "application/vnd.google-apps.shortcut": "Shortcuts",
    "application/msword": "Old Word (.doc) files",
}


class DriveRefused(Exception):
    """A pick that can't be imported; the message is shown to the user."""


@dataclass
class DriveFile:
    file_id: str
    name: str
    ext: str
    data: bytes
    link: str


def _filename(name: str, ext: str) -> str:
    name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", " ", name).strip() or "Drive file"
    stem = re.sub(r"\.(pdf|docx|txt|md|markdown)$", "", name, flags=re.I)[:150].strip() or "Drive file"
    return f"{stem}.{ext}"


def _check(resp: httpx.Response) -> None:
    if resp.status_code in (401, 403):
        raise DriveRefused("Google didn't allow access to that file. Pick it again.")
    if resp.status_code == 404:
        raise DriveRefused("That file wasn't found in your Drive, or DocuMind wasn't given access to it.")
    if resp.status_code >= 400:
        raise DriveRefused("Google Drive couldn't send that file right now. Try again in a minute.")


def fetch(file_id: str, token: str, max_bytes: int, client: httpx.Client | None = None) -> DriveFile:
    """Download (or export) one picked file. Raises DriveRefused with a readable reason."""
    if not _FILE_ID.match(file_id or ""):
        raise DriveRefused("That doesn't look like a Google Drive file.")
    if not token or len(token) > 4096 or any(c.isspace() for c in token):
        raise DriveRefused("Google didn't allow access to that file. Pick it again.")
    auth = {"Authorization": f"Bearer {token}"}
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
    try:
        meta = client.get(f"{API}/{file_id}", headers=auth,
                          params={"fields": "id,name,mimeType,size,webViewLink,trashed", "supportsAllDrives": "true"})
        _check(meta)
        info = meta.json()
        mime = info.get("mimeType") or ""
        if mime in EXPORT_PDF:
            ext, url, params = "pdf", f"{API}/{file_id}/export", {"mimeType": "application/pdf"}
        elif mime in DIRECT:
            ext, url, params = DIRECT[mime], f"{API}/{file_id}", {"alt": "media", "supportsAllDrives": "true"}
            if int(info.get("size") or 0) > max_bytes:
                raise DriveRefused(f"That file is larger than {max_bytes // (1024 * 1024)} MB.")
        else:
            what = NAMES.get(mime) or (f"{mime.split('/')[0].capitalize()} files" if "/" in mime else "Files of that type")
            raise DriveRefused(f"{what} can't be imported. Pick a PDF, Word (.docx), text file, Google Doc or Google Slides.")
        data = bytearray()
        with client.stream("GET", url, headers=auth, params=params) as resp:
            if resp.status_code == 403 and ext == "pdf" and mime in EXPORT_PDF:
                raise DriveRefused("Google can't export a document this large. Download it as PDF and upload that.")
            _check(resp)
            for chunk in resp.iter_bytes():
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise DriveRefused(f"That file is larger than {max_bytes // (1024 * 1024)} MB.")
    finally:
        if own:
            client.close()
    if not data:
        raise DriveRefused("That file is empty.")
    link = info.get("webViewLink") or f"https://drive.google.com/file/d/{file_id}/view"
    if not str(link).startswith("https://"):
        link = f"https://drive.google.com/file/d/{file_id}/view"
    return DriveFile(file_id=file_id, name=_filename(info.get("name") or "", ext), ext=ext, data=bytes(data), link=link)
