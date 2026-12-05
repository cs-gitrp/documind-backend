"""
Import from Dropbox (the Dropbox Chooser, picked in the browser).

The Chooser runs in the browser with only a public app key: DocuMind gets no Dropbox sign-in and keeps none.
For each picked file it hands over a temporary direct link (`linkType: "direct"`), and the API downloads it once.

  * Only Dropbox's content host is contacted (https, *.dropboxusercontent.com), and redirects are followed by hand
    only within it, so the link can't be used to reach anything else (no SSRF).
  * The type comes from the file name: PDF, Word (.docx) and text (.txt, .md) are imported; anything else is
    refused with what to pick instead.
  * The 25 MB cap is counted while streaming.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

TIMEOUT = httpx.Timeout(20.0, connect=10.0)
MAX_REDIRECTS = 3
TYPES = {"pdf": "pdf", "docx": "docx", "txt": "txt", "md": "txt", "markdown": "txt"}


class DropboxRefused(Exception):
    """A pick that can't be imported; the message is shown to the user."""


@dataclass
class DropboxFile:
    name: str
    ext: str
    data: bytes


def _allowed(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return (parts.scheme == "https" and parts.port in (None, 443) and not parts.username
            and (host == "dl.dropboxusercontent.com" or host.endswith(".dropboxusercontent.com")))


def _filename(name: str, ext: str) -> str:
    name = re.sub(r"[\\/:*?\"<>|\x00-\x1f]+", " ", name).strip()
    stem = re.sub(r"\.(pdf|docx|txt|md|markdown)$", "", name, flags=re.I)[:150].strip() or "Dropbox file"
    return f"{stem}.{ext}"


def fetch(url: str, name: str, max_bytes: int, client: httpx.Client | None = None) -> DropboxFile:
    """Download one file the Chooser picked. Raises DropboxRefused with a readable reason."""
    if not url or len(url) > 4000 or not _allowed(url):
        raise DropboxRefused("That isn't a Dropbox file link. Pick the file again.")
    suffix = (name or "").rsplit(".", 1)[-1].lower() if "." in (name or "") else ""
    ext = TYPES.get(suffix)
    if ext is None:
        raise DropboxRefused("That file type can't be imported. Pick a PDF, Word (.docx) or text file.")
    own = client is None
    client = client or httpx.Client(timeout=TIMEOUT, follow_redirects=False)
    data = bytearray()
    try:
        for _ in range(MAX_REDIRECTS + 1):
            with client.stream("GET", url) as resp:
                if resp.is_redirect:
                    nxt = str(resp.url.join(resp.headers.get("location", "")))
                    if not _allowed(nxt):
                        raise DropboxRefused("Dropbox sent the file from somewhere unexpected, so it wasn't imported.")
                    url = nxt
                    continue
                if resp.status_code in (401, 403, 404, 410):
                    raise DropboxRefused("That Dropbox link has expired. Pick the file again.")
                if resp.status_code >= 400:
                    raise DropboxRefused("Dropbox couldn't send that file right now. Try again in a minute.")
                for chunk in resp.iter_bytes():
                    data.extend(chunk)
                    if len(data) > max_bytes:
                        raise DropboxRefused(f"That file is larger than {max_bytes // (1024 * 1024)} MB.")
                break
        else:
            raise DropboxRefused("Dropbox redirected too many times. Try again in a minute.")
    finally:
        if own:
            client.close()
    if not data:
        raise DropboxRefused("That file is empty.")
    return DropboxFile(name=_filename(name, ext), ext=ext, data=bytes(data))
