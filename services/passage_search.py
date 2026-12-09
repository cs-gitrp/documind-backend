"""
2.1 global search: the passages that match a query across a collection or the whole library, with document and
page, and no LLM call (docs/product/PLAN-2.1.md, step A3).

Lighter than a chat's retrieval (services/library_search.py), because a search box should answer in well under a
second: each document gives its best few passages the cheap way (BM25 + vectors, RRF), and only the strongest
POOL of them go through the cross-encoder (~45 ms a pair on the Space's CPU).
"""

from __future__ import annotations

import logging
import re
import time

logger = logging.getLogger(__name__)

PER_DOC = 3
POOL = 15
SNIPPET = 320


def _snippet(text: str, query: str) -> str:
    """The passage around the first query word that appears in it, cut at word boundaries."""
    text = " ".join(text.split())
    if len(text) <= SNIPPET:
        return text
    words = [w for w in re.findall(r"\w{3,}", query.lower())]
    low = text.lower()
    at = min((low.find(w) for w in words if low.find(w) >= 0), default=0)
    start = max(0, at - SNIPPET // 3)
    start = text.rfind(" ", 0, start) + 1 if start else 0
    cut = text[start:start + SNIPPET]
    cut = cut[: cut.rfind(" ")] if len(cut) == SNIPPET and " " in cut else cut
    return ("… " if start else "") + cut + (" …" if start + len(cut) < len(text) else "")


def search(docs: list, query: str, limit: int = 10) -> dict:
    """{"results": [{doc_id, doc_name, page, chunk_id, snippet, score}], "searched": n, "ms": t}."""
    from services.retrieval import _rerank, retrieve_hybrid

    t0 = time.perf_counter()
    pool: list[dict] = []
    for d in docs:
        try:
            found = retrieve_hybrid(d.id, query, top_k=PER_DOC, use_reranker=False)
        except FileNotFoundError:
            continue
        except Exception:  # noqa: BLE001 — one broken index mustn't stop the others
            logger.exception("passage search skipped %s", d.id)
            continue
        pool += [{**c, "doc_id": d.id, "doc_name": d.filename} for c in found]
    pool.sort(key=lambda c: -c.get("rrf_score", 0))
    pool = pool[:POOL]
    for i, c in enumerate(pool):                       # chunk ids repeat across documents: unique ids for the reranker
        c["orig_chunk_id"], c["chunk_id"] = c["chunk_id"], i
    ranked = _rerank(query, pool, min(limit, len(pool))) if pool else []
    results = [{"doc_id": c["doc_id"], "doc_name": c["doc_name"], "page": c.get("page"), "chunk_id": c["orig_chunk_id"],
                "snippet": _snippet(c["chunk"], query), "score": round(float(c.get("rerank_score", 0)), 3)} for c in ranked]
    return {"results": results, "searched": len(docs), "ms": round((time.perf_counter() - t0) * 1000)}
