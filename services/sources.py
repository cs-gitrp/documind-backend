"""
S2 source viewer support: where each passage sits on its page, and the page text itself
(PRD §5.2 S2, TRD §6 S2).

Spans are recorded at ingestion (character offsets of each chunk in its page's extracted text). Documents
indexed before that get them computed on first read, from the stored file, so nothing needs re-indexing.
The web app highlights PDFs by matching the passage text in pdf.js's own text layer (its text differs
slightly from PyMuPDF's); spans and page text serve the TXT/DOCX view and the API.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path

from config import INDEX_DIR, UPLOAD_DIR

_WS = re.compile(r"\s+")


def find_span(page_text: str, chunk: str, start: int = 0) -> tuple[int, int] | None:
    """Character span of `chunk` in `page_text`: exact first, then whitespace-insensitive."""
    i = page_text.find(chunk, start)
    if i < 0:
        i = page_text.find(chunk)
    if i >= 0:
        return i, i + len(chunk)
    # Whitespace-insensitive: build a regex that allows any run of whitespace between words.
    words = chunk.split()
    if not words:
        return None
    pattern = r"\s+".join(re.escape(w) for w in words[:400])
    m = re.search(pattern, page_text)
    return (m.start(), m.end()) if m else None


def compute_spans(page_texts: list[dict], chunks: list[str], chunk_pages: list[int]) -> list[list[int] | None]:
    """Spans for chunks produced page by page (as ingestion does), in order."""
    by_page = {p["page"]: p["text"] for p in page_texts}
    cursor: dict[int, int] = {}
    out: list[list[int] | None] = []
    for chunk, page in zip(chunks, chunk_pages, strict=False):
        text = by_page.get(page, "")
        span = find_span(text, chunk, cursor.get(page, 0))
        if span:
            cursor[page] = span[0] + 1
        out.append(list(span) if span else None)
    return out


# ── Reading stored documents ─────────────────────────────────────────────

_cache: OrderedDict[tuple[str, float], dict[int, str]] = OrderedDict()
_lock = threading.Lock()
CACHE_DOCS = 6


def _file(doc_id: str) -> Path | None:
    return next(iter(Path(UPLOAD_DIR).glob(f"{doc_id}.*")), None)


def pages(doc_id: str) -> dict[int, str]:
    """Page number -> extracted text, for a stored upload (small LRU cache keyed by file mtime). Parsed in the
    limited child process, like the upload was (services/safe_parse.py)."""
    from services.ingestion import read_document

    path = _file(doc_id)
    if path is None:
        raise FileNotFoundError(f"No stored file for document {doc_id}")
    key = (doc_id, os.path.getmtime(path))
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    page_texts, _ = read_document(str(path), path.suffix.lstrip(".").lower())
    result = {p["page"]: p["text"] for p in page_texts}
    with _lock:
        _cache[key] = result
        while len(_cache) > CACHE_DOCS:
            _cache.popitem(last=False)
    return result


def _meta(doc_id: str, index_dir: str | Path = INDEX_DIR) -> dict:
    with open(Path(index_dir) / f"{doc_id}_meta.json", encoding="utf-8") as f:
        return json.load(f)


def chunk(doc_id: str, chunk_id: int) -> dict:
    """The full passage with its page and span (span computed from the stored file if it predates spans)."""
    meta = _meta(doc_id)
    chunks = meta["chunks"]
    if not 0 <= chunk_id < len(chunks):
        raise IndexError(chunk_id)
    page = (meta.get("pages") or [1] * len(chunks))[chunk_id]
    spans = meta.get("spans")
    span = spans[chunk_id] if spans and chunk_id < len(spans) else None
    if span is None:
        try:
            found = find_span(pages(doc_id).get(page, ""), chunks[chunk_id])
            span = list(found) if found else None
        except FileNotFoundError:
            span = None
    return {"chunk_id": chunk_id, "page": page, "text": chunks[chunk_id], "span": span}
