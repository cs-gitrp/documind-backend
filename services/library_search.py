"""
Chats across several documents (the new chat screen): retrieval over a set of documents, or the whole library.

Each document is searched the cheap way first (BM25 + vectors, fused with RRF; no reranking), its best candidates
are pooled, and the cross-encoder reranks the pool once, so a library of many documents costs one rerank pass,
not one per document. Chunk numbers repeat across documents, so the pool gets temporary unique ids for the
reranker and the real ones back afterwards. Every passage keeps its document id and name, for citations.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)
PER_DOC = 12         # candidates each document contributes to the pool (6 lost the evidence passage: 89.6% vs 97.9%
#                      single-document, 7-doc library eval 9 Dec; 12/60 -> 95.8% for ~0.6 s, evals/workspace)
POOL_MAX = 60        # the reranker scores at most this many passages (one pair at a time, ~45 ms each)


def search(docs: list, query: str, top_k: int = 5, widen: float = 0.0) -> list[dict]:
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
    pool.sort(key=lambda c: -c.get("rrf_score", 0))
    pool = pool[:POOL_MAX] + scored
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
