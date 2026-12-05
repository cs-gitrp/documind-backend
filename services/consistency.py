"""
R3 Contradiction and gap finder (PRD R3, TRD §6 R3): the document checked against itself.

  numbers      shares of one whole that add up to more than 100%; "three risks" followed by four
  statements   two passages that say different things about the same subject: a different number for the
               same measure, one negated, or opposite words ("grew" / "fell")
  gaps         "see Section 5" / "described in Appendix B" when no such heading exists

Candidates come from cheap, explainable rules over sentence pairs that are close in meaning (MiniLM); the LLM
only confirms the top few, in one call (quota-bounded). Deterministic findings (gaps, sums, counts) need no
LLM. Every finding cites the passages involved.
"""

from __future__ import annotations

import logging
import re

import numpy as np

from services import artifacts, features, jobs

logger = logging.getLogger(__name__)
features.register("consistency", default=True)

VERSION = "1"
PAIR_SIMILARITY = 0.78
MAX_CONFIRM = 20       # pairs the LLM confirms, all in one call

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
_NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(\s?%| percent)?")
_NEG = re.compile(r"\b(not|no|never|none|cannot|without|neither|nor)\b|n't\b", re.I)
_OPPOSITES = [("increase", "decrease"), ("grew", "fell"), ("grow", "shrink"), ("rose", "fell"), ("higher", "lower"),
              ("more", "less"), ("gain", "loss"), ("profit", "loss"), ("approved", "rejected"), ("required", "optional"),
              ("allowed", "prohibited"), ("before", "after"), ("above", "below"), ("improved", "worsened")]
_WORDNUM = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_REF = re.compile(r"\b(?:see|in|described in|discussed in|covered in|refer to|listed in|shown in|detailed in|per)\s+"
                  r"(section|chapter|appendix|annex|part)\s+([0-9]+(?:\.[0-9]+)*|[A-Z])\b", re.I)


def _furniture(chunks: list[dict]) -> list[list[str]]:
    """Running headers/footers: 5-word sequences (digits ignored) that recur in many passages."""
    from collections import Counter

    shape = lambda w: re.sub(r"\d+", "#", w.lower())  # noqa: E731
    counts: Counter = Counter()
    for c in chunks:
        words = [shape(w) for w in c["chunk"].split()]
        counts.update({tuple(words[i:i + 5]) for i in range(len(words) - 4)})
    floor = max(3, len(chunks) // 5)
    return [list(g) for g, n in counts.items() if n >= floor]


def _strip(text: str, furniture: list[list[str]]) -> str:
    words = text.split()
    shaped = [re.sub(r"\d+", "#", w.lower()) for w in words]
    drop = [False] * len(words)
    for g in furniture:
        for i in range(len(words) - 4):
            if shaped[i:i + 5] == g:
                for k in range(i, i + 5):
                    drop[k] = True
    return " ".join(w for w, d in zip(words, drop, strict=True) if not d)


def sentences(chunks: list[dict]) -> list[dict]:
    """
    Real, whole sentences. Left out: running headers and footers (word sequences recurring across many
    passages, even when glued to a sentence), a passage's first fragment (passages overlap, so it may start
    mid-sentence), an unfinished last sentence, the same sentence seen in two overlapping passages, and
    fragments without enough words.
    """
    furniture = _furniture(chunks)
    out, seen = [], set()
    for c in chunks:
        parts = _SENT.split(_strip(" ".join(c["chunk"].split()), furniture))
        for k, s in enumerate(parts):
            s = s.strip()
            if (k == 0 and c["chunk_id"] > 0) or (k == len(parts) - 1 and not re.search(r"[.!?]['\")]?$", s)):
                continue
            if not 6 <= len(s.split()) <= 80 or len(re.findall(r"\b[a-z]{3,}\b", s)) < 4 or s in seen:
                continue
            seen.add(s)
            out.append({"text": s, "chunk_id": c["chunk_id"], "page": c["page"]})
    return out


# A number right after one of these is a label, not a measure ("Table 3", "Section 4.2", "Page 12", "Tier 2").
_LABEL = re.compile(r"\b(table|figure|fig|section|chapter|appendix|page|step|tier|category|level|phase|part|item|"
                    r"version|rev|no|number|q|cswp|sp)\.?\s*$", re.I)


def _numbers(s: str) -> list[str]:
    """Quantities in a sentence (identifiers like table, section and page numbers left out)."""
    out = []
    for m in _NUM.finditer(s):
        before = s[:m.start()]
        # "Table 3", and codes after an all-caps name: "MEASURE 3.1", "GOVERN 1", "SOC 2", "ISO 27001"
        if _LABEL.search(before) or re.search(r"\b[A-Z]{2,}[\w.-]*\s*$", before):
            continue
        out.append(m.group(1).replace(",", "") + ("%" if m.group(2) else ""))
    return out


def _content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", s.lower())}


def why_suspicious(a: str, b: str) -> str | None:
    """Rule that makes two similar sentences worth a closer look, or None."""
    na, nb = _numbers(a), _numbers(b)
    shared = _content_words(a) & _content_words(b)
    if na and nb and set(na) != set(nb) and len(shared) >= 3 and \
            any(n.endswith("%") for n in na) == any(n.endswith("%") for n in nb):
        return "different numbers for the same thing"
    if len(_NEG.findall(a)) != len(_NEG.findall(b)) and len(shared) >= 4:      # counted: one may already have a "not"
        return "one says the opposite (negation)"
    la, lb = a.lower(), b.lower()
    for x, y in _OPPOSITES:
        if (re.search(rf"\b{x}", la) and re.search(rf"\b{y}", lb)) or (re.search(rf"\b{y}", la) and re.search(rf"\b{x}", lb)):
            if len(shared) >= 3:
                return f"opposite words ({x} / {y})"
    return None


def statement_candidates(sents: list[dict]) -> list[dict]:
    if len(sents) < 2:
        return []
    from services.embeddings import get_model

    v = get_model().encode([s["text"] for s in sents])
    sims = v @ v.T
    out = []
    for i, j in zip(*np.where(np.triu(sims, 1) >= PAIR_SIMILARITY), strict=True):
        a, b = sents[i], sents[j]
        if a["chunk_id"] == b["chunk_id"] or a["text"] == b["text"]:
            continue
        reason = why_suspicious(a["text"], b["text"])
        if reason:
            out.append({"a": a, "b": b, "similarity": round(float(sims[i, j]), 3), "rule": reason})
    out.sort(key=lambda x: -x["similarity"])
    return out[:MAX_CONFIRM]


def number_findings(chunks: list[dict]) -> list[dict]:
    """Deterministic: shares of one whole over 100% in one sentence; a stated count that its list contradicts."""
    found = []
    for c in chunks:
        text = " ".join(c["chunk"].split())
        for s in _SENT.split(text):
            pcts = [float(n) for n, pct in _NUM.findall(s) if pct]
            if len(pcts) >= 2 and re.search(r"\b(of (the )?(total|whole)|of all|shares?|split|breakdown|accounts? for|made up)\b", s, re.I) \
                    and sum(pcts) > 100.5:
                found.append({"kind": "numbers", "summary": f"Shares in one statement add up to {sum(pcts):g}%",
                              "detail": s, "cites": [{"chunk_id": c["chunk_id"], "page": c["page"]}], "confirmed_by": "arithmetic"})
        m = re.search(r"\b(two|three|four|five|six|seven|eight|nine|ten)\s+([a-z]+(?:\s[a-z]+)?)\s+(?:were|are|was)\s+"
                      r"(?:flagged|identified|listed|noted|named|found)\b", text, re.I)
        if m:
            said = _WORDNUM[m.group(1).lower()]
            after = text[m.end():]
            ordinals = re.findall(r"\b(First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth)\b", after)
            if len(ordinals) >= 2 and len(ordinals) != said:
                found.append({"kind": "numbers", "summary": f"Says {m.group(1)} {m.group(2)}, then lists {len(ordinals)}",
                              "detail": text[m.start():m.start() + 300], "cites": [{"chunk_id": c["chunk_id"], "page": c["page"]}],
                              "confirmed_by": "count"})
    return found


def gap_findings(chunks: list[dict], outline: list[dict]) -> list[dict]:
    """References to sections, chapters or appendices that the document never contains."""
    full = "\n".join(c["chunk"] for c in chunks)
    titles = " \n".join(t.get("title", "") for t in outline)
    found, seen = [], set()
    for c in chunks:
        for m in _REF.finditer(c["chunk"]):
            kind, ident = m.group(1).lower(), m.group(2)
            # "section 2005(d)(3) of title 10 of the U.S. Code", "section 5 of the Act": another document.
            if re.match(r"[\s(\w)]{0,12}\s*of\s+(title|the\s+[A-Z]|this\s+(act|code)|\[)|[\s(\w)]{0,12}\s*(u\.?s\.?c|cfr)\b",
                        c["chunk"][m.end():m.end() + 60], re.I):
                continue
            key = (kind, ident.lower())
            if key in seen:
                continue
            seen.add(key)
            label = rf"\b{kind}\s+{re.escape(ident)}\b"
            # One line: "\s" would let an index letter ("Q") join the next line's word into a fake heading.
            heading_line = rf"(?m)^[ \t]*(?:{kind}[ \t]+)?{re.escape(ident)}[.:)]?[ \t]+[A-Z][^\n]{{2,80}}$"
            mentions = len(re.findall(label, full, re.I))
            # "see Section 3, Leverage in the Financial Sector": the section exists if its named title does.
            named = re.match(r",\s*([A-Z][^,;.)]{4,60})", c["chunk"][m.end():m.end() + 70])
            title_found = bool(named) and len(re.findall(re.escape(named.group(1).strip()), full)) >= 2
            if re.search(label, titles, re.I) or re.search(heading_line, full, re.I) or mentions > 2 or title_found:
                continue
            found.append({"kind": "gap", "summary": f"Refers to {kind} {ident}, which the document doesn't contain",
                          "detail": " ".join(c["chunk"][max(0, m.start() - 120):m.end() + 120].split()),
                          "cites": [{"chunk_id": c["chunk_id"], "page": c["page"]}], "confirmed_by": "outline"})
    return found


CONFIRM = """Below are pairs of statements from the same document. For each pair, decide whether they contradict
each other: they cannot both be true about the same thing at the same time. Different time periods, different
subjects, or one being more detailed is NOT a contradiction.

{pairs}

Return ONLY JSON: {{"results": [{{"id": 1, "contradiction": true or false, "explanation": "one sentence"}}]}}"""


def confirm(cands: list[dict]) -> list[dict] | None:
    """LLM confirmation of statement candidates (one call). None if the model is unavailable."""
    if not cands:
        return []
    from services.claim_check import parse_json_object
    from services.injection import sanitize
    from services.llm_router import AllProvidersFailed, complete

    pairs = "\n\n".join(f"{i}. A (page {c['a']['page']}): {sanitize(c['a']['text'])}\n   B (page {c['b']['page']}): "
                        f"{sanitize(c['b']['text'])}" for i, c in enumerate(cands, 1))
    try:
        raw, _ = complete("judge", [{"role": "user", "content": CONFIRM.format(pairs=pairs)}], temperature=0.0, max_tokens=2000)
    except AllProvidersFailed:
        return None
    results = {r.get("id"): r for r in (parse_json_object(raw) or {}).get("results", []) if isinstance(r, dict)}
    out = []
    for i, c in enumerate(cands, 1):
        r = results.get(i) or {}
        if r.get("contradiction") is True:
            out.append({"kind": "statements", "summary": str(r.get("explanation") or c["rule"]).strip(),
                        "detail": f"“{c['a']['text']}” vs “{c['b']['text']}”", "rule": c["rule"],
                        "cites": [{"chunk_id": c["a"]["chunk_id"], "page": c["a"]["page"]},
                                  {"chunk_id": c["b"]["chunk_id"], "page": c["b"]["page"]}], "confirmed_by": "model"})
    return out


def build(doc_id: str, filename: str, file_path: str | None, report: jobs.Report) -> jobs.BuildOutput:
    import config
    from services.brief import load_chunks, pdf_outline

    chunks = load_chunks(doc_id, config.INDEX_DIR)
    if not chunks:
        raise jobs.UserFacingError("This document has no text to check.")
    report("Checking numbers and references", 10)
    findings = number_findings(chunks) + gap_findings(chunks, pdf_outline(file_path) or [])
    report("Comparing statements across the document", 40)
    cands = statement_candidates(sentences(chunks))
    report("Confirming possible contradictions", 70)
    confirmed = confirm(cands)
    stats = {"passages": len(chunks), "candidates": len(cands), "confirmed": None if confirmed is None else len(confirmed),
             "statements_checked": confirmed is not None}
    findings += confirmed or []
    return jobs.BuildOutput(payload={"findings": findings, "stats": stats})


@artifacts.register("consistency", version=VERSION, feature="consistency", est_tokens=4000)
def build_consistency(doc, params, report):
    from pathlib import Path

    from config import UPLOAD_DIR

    path = next((str(p) for p in Path(UPLOAD_DIR).glob(f"{doc.id}.*")), None)
    return build(doc.id, doc.filename, path, report)

