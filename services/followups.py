"""
C1 suggested follow-ups: 2-3 next questions under an answer, each one answerable from the document
(PRD §5.6, TRD §6 C1).

One small LLM call proposes candidates from the question, the answer and its passages; each candidate
must then retrieve a passage the reranker scores as relevant (the same bar the agent uses for "strong"
evidence), so a suggestion never leads to "I cannot find this information". Suggestions are computed
after the answer finished (GET /api/chat/messages/{id}/followups), never inside the answer stream,
and cached on the message.
"""

from __future__ import annotations

import logging

from services import features, quota
from services.claim_check import parse_json_object
from services.injection import REMINDER, Fence, fence_passages, system_message

logger = logging.getLogger(__name__)
features.register("followups", default=True)

MAX_SUGGESTIONS = 3
CANDIDATES = 5
MIN_RERANK = 0.2           # = graph_agent.WEAK_EVIDENCE: below this the agent treats retrieval as weak
EST_TOKENS = 1500

PROMPT = """A user is reading a document and just asked a question. {situation}

Rules:
- Each must be answerable from the document. Use the passages below as a guide to what it covers.
- Each must add something new: not a rephrasing of the question or of each other.
- Short and natural (under 14 words), in the same language as the user's question.
- About the substance (findings, numbers, ideas, steps, risks), not the publication itself: no questions about
  where to download it, its version numbering, contact emails, or which section defines what.
- Never put a number, count or name in a question unless the passages state it ("the three functions" is
  wrong if the document lists four). When unsure, ask open questions ("What are the core functions?").
- No yes/no questions and no questions about the assistant itself.

Question: {question}

Answer given (for context): {answer}

Passages from the document:
{passages}

{reminder}

Return ONLY JSON: {{"questions": ["...", "..."]}}"""

NEXT = "Suggest {n} short follow-up questions they might ask next, about THIS document."
RECOVERY = ("The document did not answer it. Suggest {n} short, related questions that the passages below DO "
            "answer, so the user has somewhere useful to go next.")

REFUSALS = ("cannot find this information", "doesn't say", "does not say", "not stated in the")


def _is_refusal(answer: str) -> bool:
    from services.language import REFUSALS as LOCAL_REFUSALS

    a = answer.lower()
    return len(a) < 400 and any(r in a for r in (*REFUSALS, *LOCAL_REFUSALS))


def _normal(q: str) -> str:
    return " ".join(q.lower().replace("?", "").split())


def suggest(question: str, answer: str, passages: list[dict], doc_id: str) -> dict:
    """
    {"kind": "next" | "recovery", "questions": [...]}: up to MAX_SUGGESTIONS answerable questions.
    After a refusal the kind is "recovery": related questions the document does answer, so a
    "cannot find" is never a dead end. Empty when off, out of quota, or nothing qualifies.
    """
    refused = _is_refusal(answer)
    kind = "recovery" if refused else "next"
    return {"kind": kind, "questions": _suggest(question, answer, passages, doc_id, refused)}


def _suggest(question: str, answer: str, passages: list[dict], doc_id: str, refused: bool) -> list[str]:
    from services.llm_router import AllProvidersFailed, complete
    from services.retrieval import retrieve_hybrid

    if not features.enabled("followups") or not answer.strip() or not passages:
        return []
    if not quota.allow_tokens(EST_TOKENS, background=True):
        return []
    fence = Fence()
    situation = (RECOVERY if refused else NEXT).format(n=CANDIDATES)
    prompt = PROMPT.format(situation=situation, question=question[:500], answer=answer[:1500],
                           passages=fence_passages(passages[:5], fence), reminder=REMINDER)
    try:
        raw, _ = complete("rewrite", [system_message(fence, "You suggest questions a reader could ask about their document."),
                                      {"role": "user", "content": prompt}], temperature=0.4, max_tokens=500)
    except AllProvidersFailed as e:
        logger.info("follow-ups skipped: %s", e)
        return []
    if fence.canary in raw:
        return []
    candidates = (parse_json_object(raw) or {}).get("questions") or []
    seen = {_normal(question)}
    out: list[str] = []
    for q in candidates:
        if not isinstance(q, str):
            continue
        q = " ".join(q.split()).strip()
        if not (8 <= len(q) <= 140) or _normal(q) in seen:
            continue
        seen.add(_normal(q))
        try:
            hits = retrieve_hybrid(doc_id, q, top_k=1, rerank_query=q)
        except FileNotFoundError:
            return []
        best = max((float(h.get("rerank_score", 0)) for h in hits), default=0.0)
        if best >= MIN_RERANK:
            out.append(q if q.endswith("?") else q + "?")
        if len(out) == MAX_SUGGESTIONS:
            break
    return out
