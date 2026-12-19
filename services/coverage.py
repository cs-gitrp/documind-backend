"""
R2 Partial answers and confidence (PRD R2, TRD §6 R2). No prompt change: both are computed after the answer.

Coverage: a question with several parts ("What was revenue, and how many employees?") is split by rules. A part is
"not covered" only when the answer itself says the document doesn't give it, and MiniLM picks which part that is
about. With no such admission, the parts are marked covered only if each clearly matches a sentence of a cited answer;
otherwise there are no chips. (Until 11 Dec a part with no similar sentence counted as missing: "why did it grow?"
against "Growth was driven by Atlas [1]" scores 0.18, so answered parts were reported as "not in the document".)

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
VERSION = 2             # 11 Dec 2026: "not covered" only when the answer says so
_CITE = re.compile(r"\[(\d{1,2})\]|【(\d{1,2})(?:†[^】]*)?】")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9*\"'(])|\n+")
_NOT_SAID = re.compile(r"\b(does not|doesn't|do not|don't|isn't|is not|aren't|are not|no (information|mention|details?)|"
                       r"not (stated|mentioned|specified|covered|provided|given|included)|cannot find|can't find)\b", re.I)
_WH = r"(what|how|why|which|who|whom|when|where|does|do|is|are|can|should|will|did)"


def split_parts(question: str) -> list[str]:
    """Rule-based split into sub-questions: '?' boundaries, then 'and/also <wh-word>'. One part if none.
    A quoted passage is never cut: "…since ancient times and is now widely grown…" isn't two questions."""
    from services.conversation import QUOTED

    q = " ".join(question.split())
    quotes: list[str] = []

    def hide(m: re.Match) -> str:
        quotes.append(m.group(0))
        return f"\x00{len(quotes) - 1}\x00"

    def shown(part: str) -> str:
        return re.sub(r"\x00(\d+)\x00", lambda m: quotes[int(m.group(1))], part)

    parts = [p.strip(" ,;") for p in re.split(r"\?\s*", QUOTED.sub(hide, q)) if p.strip(" ,;")]
    out: list[str] = []
    for p in parts:
        pieces = re.split(rf",?\s+\b(?:and|also|plus|as well as)\b\s+(?={_WH}\b)", p, flags=re.I)
        out += [shown(x.strip(" ,;")) for x in pieces if len(x.split()) >= 2]
    return out or [q]


# The answer itself says the document is silent ("the document doesn't mention X", "no information on Y"). Narrower
# than coverage's negation check on purpose: "the policy does not apply to contractors" is a fact, not a gap.
SILENT = re.compile(
    r"\b(documents?|passages?|text|reports?|notes?|files?|sources?)\b[^.!?]{0,60}?\b(does not|doesn't|do not|don't|did not|"
    r"didn't)\s+(say|mention|state|specify|cover|include|provide|give|contain|describe|discuss|explain|define|list)\b|"
    # "it/they don't define ..." only with verbs about saying: "it does not include dental cover" is a fact
    r"\b(it|they)\s+(does not|doesn't|do not|don't|did not|didn't)\s+(say|mention|state|specify|describe|discuss|"
    r"explain|define)\b|"
    r"\bnot (stated|mentioned|specified|covered|provided|given|described|defined|discussed|explained) in the\b|"
    r"\bno (information|mention|details?|data)\b[^.!?]{0,40}\b(about|on|regarding|for|of)\b|"
    r"\b(cannot|can't|could not|couldn't) find\b",
    re.I,
)
_STATES = r"(?:stated|mentioned|specified|described|discussed|explained|defined)"
_ADMITS = re.compile(rf"\b(?:is|are|was|were)(?:n't| not) {_STATES}\b|\b(?:not|never) {_STATES} (?:anywhere|there|here)\b|"
                     r"\bnone of the (?:passages?|documents?|files?|sources?)\b|\bunable to find\b|\bthere(?: is|'s) no (?:information|mention|details?)\b", re.I)
_CLAUSE = re.compile(r";\s+|,?\s+\b(?:but|however|although|though|while)\b,?\s+", re.I)
_HEADING = re.compile(r"#{1,6}\s+.{1,80}|\*\*[^*]{1,80}\*\*:?")
ABOUT = 0.2         # an admission less like every part than this is about something else


def plain(text: str) -> str:
    """An answer without bold marks and curly apostrophes: "do **not**" and "doesn\u2019t" are admissions too."""
    return re.sub(r"\*\*", "", text.replace("\u2019", "'"))


def _clauses(answer: str) -> list[str]:
    """The answer's sentences, with "the rent is $10, but it doesn't say when it's due" as two."""
    from services.web_lookup import plain

    out, heading = [], ""
    for line in answer.splitlines():
        line = line.strip()
        if _HEADING.fullmatch(line):                         # "## Parking fee": what the sentences under it are about
            heading = line.strip("#*: ") + ": "
            continue
        out += [heading + c.strip() for s in _sentences(plain(line)) for c in _CLAUSE.split(s) if len(c.split()) >= 3]
    return out


def _admits(clause: str) -> bool:
    from services.followups import REFUSALS
    from services.language import REFUSALS as LOCAL_REFUSALS

    low = clause.lower()
    return bool(SILENT.search(clause) or _ADMITS.search(clause)) or any(r in low for r in (*REFUSALS, *LOCAL_REFUSALS))


def _sentences(answer: str) -> list[str]:
    return [s.strip() for s in _SENT.split(answer) if len(s.split()) >= 3]


def coverage(question: str, answer: str) -> list[dict] | None:
    """[{"part", "status": covered | not_covered}] for multi-part questions; None for a single part."""
    parts = split_parts(question)
    if len(parts) < 2:
        return None
    clauses = _clauses(answer)
    missing = [c for c in clauses if _admits(c)]
    said = [c for c in clauses if c not in missing]
    if not clauses or not _CITE.search(answer) and not missing:
        return None
    if not said:                                              # the whole answer is "I cannot find this"
        return [{"part": p, "status": "not_covered"} for p in parts]
    from services.embeddings import get_model

    m = get_model()
    pv = m.encode(parts)
    to_said = pv @ m.encode([_CITE.sub("", c) for c in said]).T
    if not missing:
        sure = all(float(row.max()) >= COVER_SIMILARITY for row in to_said)
        return [{"part": p, "status": "covered"} for p in parts] if sure else None
    to_missing = pv @ m.encode([_CITE.sub("", c) for c in missing]).T
    uncovered = set()
    for k in range(len(missing)):
        if float(to_missing[:, k].max()) >= ABOUT:
            # closer to the admission than to anything the answer did say: that contrast, not the similarity alone
            uncovered.add(int((to_missing[:, k] - to_said.max(axis=1)).argmax()))
    if len(uncovered) == len(parts):
        # each part has some admission, but one with a cited answer of its own was only short of a detail ("Sam compares
        # the leases [1]. His job title isn't specified.")
        cited = [k for k, c in enumerate(said) if _CITE.search(c)]
        uncovered = {i for i in uncovered if not cited or float(to_said[i, cited].max()) < COVER_SIMILARITY}
    if not uncovered or len(uncovered) == len(parts):
        return None                                           # about a detail, or it can't be told apart
    return [{"part": p, "status": "not_covered" if i in uncovered else "covered"} for i, p in enumerate(parts)]


def current(saved: dict | None) -> dict | None:
    """A stored or cached report, or None if it's from before the chips could be trusted."""
    return saved if saved and saved.get("v") == VERSION else None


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
    return {"v": VERSION, "parts": parts, "confidence": conf}
