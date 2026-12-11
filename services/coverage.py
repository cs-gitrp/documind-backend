"""
R2 Partial answers and confidence (PRD R2, TRD §6 R2). No prompt change: both are computed after the answer.

Coverage: a question with several parts ("What was revenue, and how many employees?") is split by rules; each
part is matched to the answer sentence closest in meaning (MiniLM). A part is "covered" when that sentence
cites a passage, "not covered" when the answer says the document doesn't give it, or when no sentence
addresses it. Shown as chips under the answer.

Confidence: the probability the answer is right, from two signals (the best rerank score among the passages
the answer cites, and the share of its sentences that cite a passage), mapped through an isotonic calibration
fitted on judged answers (evals/confidence/fit.py writes services/data/confidence.json). Refusals get none.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from services import features

features.register("coverage", default=True)

CALIBRATION = Path(__file__).with_name("data") / "confidence.json"
COVER_SIMILARITY = 0.45
_CITE = re.compile(r"\[(\d{1,2})\]|【(\d{1,2})(?:†[^】]*)?】")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\"'(])|\n+")
_NOT_SAID = re.compile(r"\b(does not|doesn't|do not|don't|isn't|is not|aren't|are not|no (information|mention|details?)|"
                       r"not (stated|mentioned|specified|covered|provided|given|included)|cannot find|can't find)\b", re.I)
_WH = r"(what|how|why|which|who|whom|when|where|does|do|is|are|can|should|will|did)"


def split_parts(question: str) -> list[str]:
    """Rule-based split into sub-questions: '?' boundaries, then 'and/also <wh-word>'. One part if none."""
    q = " ".join(question.split())
    parts = [p.strip(" ,;") for p in re.split(r"\?\s*", q) if p.strip(" ,;")]
    out: list[str] = []
    for p in parts:
        pieces = re.split(rf",?\s+\b(?:and|also|plus|as well as)\b\s+(?={_WH}\b)", p, flags=re.I)
        out += [x.strip(" ,;") for x in pieces if len(x.split()) >= 2]
    return out or [q]


def _sentences(answer: str) -> list[str]:
    return [s.strip() for s in _SENT.split(answer) if len(s.split()) >= 3]


def coverage(question: str, answer: str) -> list[dict] | None:
    """[{"part", "status": covered | not_covered}] for multi-part questions; None for a single part."""
    parts = split_parts(question)
    if len(parts) < 2:
        return None
    sents = _sentences(answer)
    if not sents:
        return [{"part": p, "status": "not_covered"} for p in parts]
    from services.embeddings import get_model

    m = get_model()
    pv, sv = m.encode(parts), m.encode([_CITE.sub("", s) for s in sents])
    sims = pv @ sv.T
    out = []
    for i, part in enumerate(parts):
        j = int(sims[i].argmax())
        best, sent = float(sims[i, j]), sents[j]
        covered = best >= COVER_SIMILARITY and bool(_CITE.search(sent)) and not _NOT_SAID.search(sent)
        out.append({"part": part, "status": "covered" if covered else "not_covered", "similarity": round(best, 3)})
    return out


def signals(answer: str, sources: list[dict]) -> dict:
    """The confidence inputs: best rerank among cited passages, share of sentences with a citation."""
    sents = _sentences(answer)
    cited_idx = {int(a or b) for a, b in _CITE.findall(answer)}
    cited = [s for i, s in enumerate(sources, 1) if i in cited_idx] or sources
    top = max((float(s.get("rerank_score") or 0) for s in cited), default=0.0)
    share = sum(bool(_CITE.search(s)) for s in sents) / len(sents) if sents else 0.0
    return {"top_rerank": round(top, 4), "cited_share": round(share, 4), "refusal": bool(_NOT_SAID.search(answer)) and not cited_idx}


def raw_score(sig: dict) -> float:
    return 0.5 * sig["top_rerank"] + 0.5 * sig["cited_share"]


@lru_cache(maxsize=1)
def _table() -> dict | None:
    return json.loads(CALIBRATION.read_text(encoding="utf-8")) if CALIBRATION.exists() else None


def calibrated(raw: float, table: dict | None = None) -> float | None:
    """Isotonic step function: the probability for the highest threshold at or below `raw`."""
    t = table or _table()
    if not t:
        return None
    p = t["p"][0]
    for x, y in zip(t["x"], t["p"], strict=True):
        if raw >= x:
            p = y
    return round(p, 3)


def confidence(answer: str, sources: list[dict]) -> dict | None:
    """None unless the calibration predicts correctness better than always saying the average (measured
    leave-one-out by evals/confidence/fit.py). On 5 Dec 2026's 93 judged answers it didn't, so it stays hidden."""
    t = _table()
    if not t or not t.get("beats_baseline"):
        return None
    sig = signals(answer, sources)
    if sig["refusal"] or not sources:
        return None
    p = calibrated(raw_score(sig))
    if p is None:
        return None
    level = "high" if p >= 0.85 else "medium" if p >= 0.6 else "low"
    reasons = []
    reasons.append("the best passage matches the question strongly" if sig["top_rerank"] >= 0.5
                   else "the passages only partly match the question" if sig["top_rerank"] >= 0.15
                   else "no passage closely matches the question")
    reasons.append("every sentence cites a passage" if sig["cited_share"] >= 0.99
                   else f"{round(sig['cited_share'] * 100)}% of sentences cite a passage")
    return {"p": p, "level": level, "reasons": reasons, **sig}


def report(question: str, answer: str, sources: list[dict]) -> dict | None:
    """What the ⟦coverage …⟧ marker carries; None when there is nothing to show."""
    parts = coverage(question, answer)
    conf = confidence(answer, sources)
    if not parts and not conf:
        return None
    return {"parts": parts, "confidence": conf}
