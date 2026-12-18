"""
Signed download links for a visitor's original files.

The download URL is opened as a plain link (new tab, the PDF viewer), so it can't carry the X-Client-Id header.
It used to rely on the document id alone, a permanent capability that ends up in page URLs, browser history
and screenshots. Now the document list (which only the owner gets) hands out a token per document:
HMAC(LINK_SIGNING_KEY, doc id + expiry). A link works for that one document until it expires (24 h); a bare
document id opens nothing.

LINK_SIGNING_KEY: set it when several API processes serve the same users (deploy/scale/); without it each
process makes its own random key at startup, and links from before a restart stop working (the web app gets
fresh ones the next time it lists documents).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import secrets
import time

TTL_S = int(os.getenv("DOWNLOAD_LINK_TTL_SECONDS", str(24 * 3600)))
_KEY = (os.getenv("LINK_SIGNING_KEY", "").strip() or secrets.token_urlsafe(32)).encode()


def _sig(doc_id: str, expires: int) -> str:
    mac = hmac.new(_KEY, f"download:{doc_id}:{expires}".encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac[:18]).decode().rstrip("=")


SHARED_TTL_S = 3600          # 2.3: a teammate's link, shorter so it dies soon after they leave the collection


def sign(doc_id: str, now: float | None = None, ttl: int | None = None) -> str:
    expires = int((time.time() if now is None else now) + (TTL_S if ttl is None else ttl))
    return f"{expires}.{_sig(doc_id, expires)}"


def valid(doc_id: str, token: str | None, now: float | None = None) -> bool:
    try:
        expires_s, sig = (token or "").split(".", 1)
        expires = int(expires_s)
    except ValueError:
        return False
    return expires >= (time.time() if now is None else now) and hmac.compare_digest(sig, _sig(doc_id, expires))
