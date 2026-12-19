"""
retrieval.py — DocuMind v2
Replaces naive FAISS IndexFlatL2 with:
  1. BM25 sparse retrieval  (rank_bm25)
  2. Dense FAISS retrieval  (all-MiniLM-L6-v2, unchanged embedding model)
  3. Reciprocal Rank Fusion (RRF) to merge both ranked lists
  4. FlashRank cross-encoder reranker  (no API key needed, runs locally)

Drop-in replacement: retrieve_chunks() signature unchanged.
New:   retrieve_hybrid()  — used by chat and eval routers.
"""

import logging
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss

from services.cpu import cpu_budget

faiss.omp_set_num_threads(cpu_budget())   # FAISS's OpenMP pool would otherwise use the host's core count
import numpy as np
from flashrank import Ranker, RerankRequest  # pip install flashrank
from rank_bm25 import BM25Okapi  # pip install rank-bm25

from config import INDEX_DIR
from services import index_cache
from services.embeddings import get_model
from services.multilingual import BASELINE_K, E5, embedder_of, query_vector, relevance

logger = logging.getLogger(__name__)

# ── FlashRank reranker (ms-marco-MiniLM-L-12-v2, ~120 MB, cached after first load)
_reranker: Ranker | None = None

def get_reranker() -> Ranker:
    global _reranker
    if _reranker is None:
        import onnxruntime as ort

        # Persistent cache next to the Hugging Face models (not /tmp, which can be wiped on boot).
        hf_home = os.getenv("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
        cache = os.getenv("FLASHRANK_CACHE", os.path.join(hf_home, "flashrank"))
        ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=cache)
        # Same model, but without onnxruntime's memory arena, which otherwise keeps peak
        # buffers allocated for the life of the process (matters on a 1 GB VM).
        model = next(Path(ranker.model_dir).glob("*.onnx"), None)
        if model is not None:
            opts = ort.SessionOptions()
            opts.enable_cpu_mem_arena = False
            opts.intra_op_num_threads = cpu_budget()      # not the host's core count (see services/cpu.py)
            opts.inter_op_num_threads = 1
            ranker.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        _reranker = ranker
    return _reranker


# ─────────────────────────────────────────────
#  Internal helpers
# ─────────────────────────────────────────────

def _load_index_and_meta(doc_id: str):
    index_path = os.path.join(INDEX_DIR, f"{doc_id}.index")
    meta_path  = os.path.join(INDEX_DIR, f"{doc_id}_meta.json")
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"No index found for document {doc_id}")
    return index_cache.load(index_path, meta_path)


@lru_cache(maxsize=32)
def _encoded(encode, query: str) -> np.ndarray:
    """The question as a vector, once: a library asks every one of its documents the same thing."""
    return encode([query]).astype(np.float32)


def _dense_retrieve(index, meta, query: str, top_k: int) -> list[dict]:
    """Standard FAISS L2 search → returns list of {chunk, chunk_id, page, score}."""
    chunks = meta["chunks"]
    pages  = meta.get("pages", [1] * len(chunks))
    kinds  = meta.get("kinds")
    embedder = embedder_of(meta)       # the document's own embedder (services/multilingual.py)
    qvec   = query_vector(query, embedder).astype(np.float32) if embedder == E5 else _encoded(get_model().encode, query)
    distances, indices = index.search(qvec, top_k)
    results = []
    for rank, idx in enumerate(indices[0]):
        # FAISS pads with -1 when top_k > number of vectors; -1 would wrap to the last chunk.
        if 0 <= idx < len(chunks):
            results.append({
                "chunk":    chunks[idx],
                "chunk_id": int(idx),
                "page":     pages[idx],
                **({"kind": kinds[idx]} if kinds and kinds[idx] != "text" else {}),   # U1: table / figure
                "score":    float(distances[0][rank]),
                "dense_rank": rank,
            })
    return results


def _bm25_retrieve(meta, query: str, top_k: int) -> list[dict]:
    """BM25 Okapi retrieval over tokenised chunk corpus."""
    chunks = meta["chunks"]
    pages  = meta.get("pages", [1] * len(chunks))
    kinds  = meta.get("kinds")
    # Simple whitespace tokenisation (good enough; you can swap in spaCy)
    bm25 = getattr(meta, "bm25", None)
    if bm25 is None:
        bm25 = BM25Okapi([c.lower().split() for c in chunks])
        if isinstance(meta, index_cache.Meta):
            meta.bm25 = bm25
    tokenised_query  = query.lower().split()
    scores = bm25.get_scores(tokenised_query)
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for rank, idx in enumerate(top_indices):
        results.append({
            "chunk":    chunks[idx],
            "chunk_id": int(idx),
            "page":     pages[idx],
            **({"kind": kinds[idx]} if kinds and kinds[idx] != "text" else {}),
            "score":    float(scores[idx]),
            "bm25_rank": rank,
        })
    return results


def _rrf_fuse(
    dense_results: list[dict],
    bm25_results:  list[dict],
    k: int = 60,
    dense_weight: float = 0.6,
    bm25_weight:  float = 0.4,
) -> list[dict]:
    """
    Reciprocal Rank Fusion.
    score(d) = Σ  weight / (k + rank(d))
    k=60 is the standard RRF constant (prevents top-rank dominance).
    """
    rrf_scores: dict[int, float] = {}
    chunk_map:  dict[int, dict]  = {}

    for rank, item in enumerate(dense_results):
        cid = item["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0) + dense_weight / (k + rank + 1)
        chunk_map[cid]  = item

    for rank, item in enumerate(bm25_results):
        cid = item["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0) + bm25_weight  / (k + rank + 1)
        if cid not in chunk_map:
            chunk_map[cid] = item

    fused = []
    for cid, rrf_score in sorted(rrf_scores.items(), key=lambda x: -x[1]):
        entry = dict(chunk_map[cid])
        entry["rrf_score"] = rrf_score
        fused.append(entry)

    return fused


def _rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """
    FlashRank cross-encoder reranker.
    Takes the RRF-fused candidates and re-scores them with a cross-encoder.
    """
    # Passages from multilingual documents already carry a calibrated score (retrieve_hybrid): the English
    # cross-encoder would sink them (Hindi recall@1 0.88 -> 0.35), so only the others are scored here and all merge.
    scored    = [c for c in candidates if c.get("multilingual")]
    if scored:
        rest = [c for c in candidates if not c.get("multilingual")]
        ranked_rest = _rerank(query, rest, len(rest)) if rest else []
        return sorted(ranked_rest + scored, key=lambda x: -x.get("rerank_score", 0.0))[:top_k]
    ranker    = get_reranker()
    passages  = [{"id": c["chunk_id"], "text": c["chunk"]} for c in candidates]
    # Score each (query, passage) pair on its own. FlashRank's model is int8 with *dynamic*
    # quantization: activation scales are computed over the whole batch, so in a batch a
    # passage's score shifted by up to 0.09 depending on which other candidates it was
    # batched with. One pair at a time makes scores deterministic, and it also bounds
    # memory: one batch of 20 long passages peaked ~490 MB above baseline (attention grows
    # with batch x tokens^2), which a 1 GB VM can't absorb.
    size      = max(1, int(os.getenv("RERANK_BATCH", "1")))
    ranked    = []
    for i in range(0, len(passages), size):
        ranked += ranker.rerank(RerankRequest(query=query, passages=passages[i:i + size]))

    # ranked is a list of {"id": ..., "text": ..., "score": ...}
    id_to_score = {r["id"]: r["score"] for r in ranked}
    for item in candidates:
        item["rerank_score"] = id_to_score.get(item["chunk_id"], 0.0)

    reranked = sorted(candidates, key=lambda x: -x["rerank_score"])
    return reranked[:top_k]


# ─────────────────────────────────────────────
#  Public API
# ─────────────────────────────────────────────

def retrieve_chunks(doc_id: str, query: str, top_k: int = 5) -> list[dict]:
    """
    LEGACY ENTRY POINT — kept for backward compatibility.
    Now internally runs hybrid retrieval + reranking.
    """
    return retrieve_hybrid(doc_id, query, top_k=top_k)


def retrieve_hybrid(
    doc_id: str,
    query:  str,
    top_k:  int  = 5,
    overretrieve_factor: int  = 4,   # fetch 4× then rerank down to top_k
    use_reranker: bool = True,
    diagnostics: bool = False,
    use_dense: bool = True,
    use_bm25: bool = True,
    rerank_query: str | None = None,
) -> list[dict] | dict[str, Any]:
    """
    Full pipeline:
        Dense (FAISS)  +  Sparse (BM25)  →  RRF fusion  →  FlashRank rerank

    Args:
        overretrieve_factor: multiplier for initial candidates before reranking
        use_dense / use_bm25: switch either retriever off (used by the ablation benchmark)
        rerank_query: text the cross-encoder scores against; defaults to `query`.
            With HyDE, pass the user's original question here.
    Returns:
        List of top_k dicts with keys: chunk, chunk_id, page, score, rrf_score, rerank_score
        When diagnostics=True, returns the final results and IDs from each pipeline stage.
    """
    from services import tracing

    if not (use_dense or use_bm25):
        raise ValueError("At least one of use_dense / use_bm25 must be enabled")

    with tracing.span("retrieval", as_type="retriever", input=query, stage="retrieval") as obs:
        t = time.perf_counter()
        index, meta = _load_index_and_meta(doc_id)
        candidate_k  = top_k * overretrieve_factor
        multi = embedder_of(meta) == E5
        if multi and use_dense:
            use_bm25 = False      # whitespace BM25 fails across languages and scripts (services/multilingual.py)
        # a multilingual document needs BASELINE_K + 1 candidates to measure how far the best stands out
        dense_k = max(candidate_k, BASELINE_K + 1) if multi else candidate_k
        dense_results = _dense_retrieve(index, meta, query, dense_k) if use_dense else []
        t_dense = time.perf_counter()
        bm25_results  = _bm25_retrieve(meta, query, candidate_k) if use_bm25 else []
        t_bm25 = time.perf_counter()
        fused         = _rrf_fuse(dense_results, bm25_results)

        if multi and dense_results:
            # no cross-encoder can score these (services/multilingual.py): the calibrated margin is the rerank
            # score, attached even without reranking so pools across documents can merge on one scale
            by_id = {r["chunk_id"]: s for r, s in zip(dense_results, relevance([1 - r["score"] / 2 for r in dense_results]))}
            for item in fused:
                item["rerank_score"], item["multilingual"] = by_id.get(item["chunk_id"], 0.0), True
            final = sorted(fused, key=lambda x: -x["rerank_score"])[:top_k] if use_reranker else fused[:top_k]
        elif use_reranker and len(fused) > 0:
            final = _rerank(rerank_query or query, fused, top_k)
        else:
            final = fused[:top_k]
        t_end = time.perf_counter()
        obs["output"] = [{"chunk_id": int(r["chunk_id"]), "page": r.get("page"), "rerank": round(float(r.get("rerank_score", 0)), 3)} for r in final]
        obs["metadata"] = {
            "doc_id": doc_id, "top_k": top_k, "candidates": len(fused),
            "dense_ms": round((t_dense - t) * 1000, 1), "bm25_ms": round((t_bm25 - t_dense) * 1000, 1),
            "rerank_ms": round((t_end - t_bm25) * 1000, 1), "reranked": bool(use_reranker),
        }

    # Normalise key names so downstream code (chat router, eval) stays unchanged
    for item in final:
        item.setdefault("score", item.get("rerank_score", item.get("rrf_score", 0.0)))

    logger.info(
        "hybrid_retrieve doc=%s candidates=%d dense=%d bm25=%d final=%d",
        doc_id, len(fused), len(dense_results), len(bm25_results), len(final),
    )

    if diagnostics:
        return {
            "results": final,
            "dense_results": dense_results,
            "bm25_results": bm25_results,
            "rrf_candidates": fused,
            "reranked_results": final,
        }

    return final
