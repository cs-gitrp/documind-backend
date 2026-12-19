"""
Documents' indexes, kept in memory for a few minutes.

A question to a whole library reads every document's index, and a hard one reads them up to four times (once for the
question, once for each of its parts, once for its dates). Reading them, and building the word index from scratch each
time, took 2 of the 7 seconds such a search took over 30 documents (11 Dec 2026).

Nothing here outlives its file: each read checks the file is still there and unchanged, and deleting a document
forgets it at once.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict

import faiss

MAX_CHUNKS = int(os.getenv("INDEX_CACHE_CHUNKS", "6000"))      # about 100 MB at most
KEEP_S = 300.0


class Meta(dict):
    """A document's meta, with what has been worked out from it (None until something needs it)."""

    bm25 = None        # its word index (services/retrieval.py)
    dates = None       # the dates each chunk gives (services/date_passages.py)


_kept: OrderedDict[str, tuple[tuple, float, object, Meta]] = OrderedDict()      # least recently used first
_lock = threading.Lock()


def _stamp(*paths: str) -> tuple:
    return tuple((s.st_mtime_ns, s.st_size) for s in map(os.stat, paths))


def load(index_path: str, meta_path: str) -> tuple[object, Meta]:
    """The index and its meta, to read and not to change. FileNotFoundError when the document has gone."""
    now = time.monotonic()
    try:
        stamp = _stamp(index_path, meta_path)                  # before reading: a file replaced meanwhile won't match it
    except FileNotFoundError:
        with _lock:
            _kept.pop(index_path, None)
        raise
    with _lock:
        for k in [k for k, v in _kept.items() if now - v[1] > KEEP_S]:
            del _kept[k]
        hit = _kept.get(index_path)
        if hit and hit[0] == stamp:
            _kept.move_to_end(index_path)
            return hit[2], hit[3]
    index = faiss.read_index(index_path)
    with open(meta_path, encoding="utf-8") as f:
        meta = Meta(json.load(f))
    with _lock:
        _kept[index_path] = (stamp, now, index, meta)
        _kept.move_to_end(index_path)
        total = sum(len(v[3].get("chunks") or ()) for v in _kept.values())
        while total > MAX_CHUNKS and len(_kept) > 1:
            _, (_, _, _, gone) = _kept.popitem(last=False)
            total -= len(gone.get("chunks") or ())
    return index, meta


def forget(doc_id: str) -> None:
    """A deleted document leaves memory too."""
    with _lock:
        for k in [k for k in _kept if os.path.basename(k) == f"{doc_id}.index"]:
            del _kept[k]
