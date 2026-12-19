"""
Chats across several documents (the new chat screen): retrieval over a set of documents, or the whole library.

Each document is searched the cheap way first (BM25 + vectors, fused with RRF; no reranking), its best candidates
are pooled, and the cross-encoder reranks the pool once, so a library of many documents costs one rerank pass,
not one per document. Chunk numbers repeat across documents, so the pool gets temporary unique ids for the
reranker and the real ones back afterwards. Every passage keeps its document id and name, for citations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import zip_longest

logger = logging.getLogger(__name__)
PER_DOC = 12         # candidates each document contributes to the pool (6 lost the evidence passage: 89.6% vs 97.9%
#                      single-document, 7-doc library eval 9 Dec; 12/60 -> 95.8% for ~0.6 s, evals/workspace)
POOL_MAX = 40        # the reranker scores at most this many passages (one pair at a time, ~45 ms each) ...
PART_POOL = 24       # ... and this many for each part of a question nothing answers whole
MAX_PARTS, PER_PART = 3, 3
FLOOR = 0.2          # = followups.MIN_RERANK: a best passage below this may or may not answer the question


@dataclass
class Found:
    chunks: list[dict]
    weak: bool          # no passage clearly answers it: only the answer model can tell, so let it read them
    dated: bool         # the question collects dates, and these passages give them (add date_passages.note)


def _strong(chunks: list[dict]) -> list[dict]:
    return [c for c in chunks if float(c.get("rerank_score", 0)) >= FLOOR]


def pick(pool: list[dict], most: int) -> list[dict]:
    """
    The passages worth the reranker's time: half the best by fused rank, half the closest in meaning, in turn.

    Fused ranks are counted inside each document, so in a big library they say little: every document has a first
    place. Distance in meaning is on one scale for all of them. Over 16 documents (48 questions, 11 Dec) the right
    passage was found 44 times picking 60 by fused rank, and 46 times picking 40 this way.
    """
    if len(pool) <= most:
        return pool
    fused = sorted(pool, key=lambda c: -c.get("rrf_score", 0))
    near = sorted((c for c in pool if "dense_rank" in c), key=lambda c: c["score"])      # score: the distance
    out, seen = [], set()
    for c in (c for pair in zip_longest(fused, near) for c in pair if c is not None):
        if id(c) not in seen:
            seen.add(id(c))
            out.append(c)
            if len(out) == most:
                break
    return out


def _by_part(docs: list, query: str, chunks: list[dict]) -> list[dict]:
    """
    "How do I descale it, and where is glass collected?": no passage answers both, so each scores about 0 for the whole
    (0.08) and 0.9 or more for its own half. The best passages of each part first, in turn, then the ones for the whole.
    """
    from services.coverage import split_parts

    parts = split_parts(query)[:MAX_PARTS]
    if len(parts) < 2:
        return chunks
    each = [search(docs, p, top_k=PER_PART, most=PART_POOL) for p in parts]
    out, seen = [], set()
    for c in [c for rank in zip_longest(*each) for c in rank if c] + chunks:
        if (c["doc_id"], c["chunk_id"]) not in seen:
            seen.add((c["doc_id"], c["chunk_id"]))
            out.append(c)
    return out[:max(len(chunks), PER_PART * len(parts))]


def gather(docs: list, query: str, top_k: int = 5) -> Found:
    """The passages to answer a question over several documents from."""
    from services import date_passages

    chunks = search(docs, query, top_k=top_k, widen=FLOOR) if docs else []
    strong = _strong(chunks)
    if chunks and not strong:
        chunks = _by_part(docs, query, chunks)
        strong = _strong(chunks)
    dates = date_passages.find(docs, query) if date_passages.wanted(query) else []
    if dates:
        have = {(c["doc_id"], c["chunk_id"]) for c in dates}
        return Found(dates + [c for c in strong if (c["doc_id"], c["chunk_id"]) not in have], not strong, True)
    return Found(chunks, bool(chunks) and not strong, False)


def search(docs: list, query: str, top_k: int = 5, widen: float = 0.0, most: int = POOL_MAX) -> list[dict]:
    """
    The top_k passages across these documents for the query: chunk dicts with doc_id and doc_name.

    widen: when even the best passage reranks below this, the closest passages by meaning are added. The reranker was
    trained on factual questions and gives every passage about 0 for a broad one ("what does Sam have to do?"), so its
    order there is noise (11 Dec: 18 of 24 such questions, answerable from the library, had no passage at 0.2).
    """
    from services.retrieval import _rerank, retrieve_hybrid

    pool: list[dict] = []
    for d in docs:
        try:
            found = retrieve_hybrid(d.id, query, top_k=PER_DOC, use_reranker=False)
        except FileNotFoundError:
            continue
        except Exception:  # noqa: BLE001 — one broken index mustn't stop the others
            logger.exception("library search skipped %s", d.id)
            continue
        for c in found:
            pool.append({**c, "doc_id": d.id, "doc_name": d.filename})
    if not pool:
        return []
    # Passages of multilingual documents come pre-scored (services/multilingual.py) and cost the reranker nothing;
    # their dense-only fusion scores are about half a hybrid one's, so they skip the cut instead of losing it.
    scored = [c for c in pool if c.get("multilingual")]
    pool = [c for c in pool if not c.get("multilingual")]
    pool = pick(pool, most) + scored
    for i, c in enumerate(pool):
        c["orig_chunk_id"], c["chunk_id"] = c["chunk_id"], i
    ranked = _rerank(query, pool, top_k)
    if max((c.get("rerank_score", 0.0) for c in ranked), default=0.0) < widen:
        near = sorted((c for c in pool if "dense_rank" in c and not c.get("multilingual")), key=lambda c: c["score"])
        picked = {id(c) for c in ranked}
        ranked += [c for c in near[:top_k] if id(c) not in picked]        # score: the L2 distance, smallest first
    for c in ranked:
        c["chunk_id"] = c.pop("orig_chunk_id")
    return ranked
