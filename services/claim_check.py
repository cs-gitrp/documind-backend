"""
claim_check.py — claim-level self-check of an answer against its passages.

Used live by the agent (role "verify", a fast model) and by the benchmark
(role "judge"). The model must quote the passage text behind every claim it
accepts; quotes are verified against the passages, and a claim whose quote
can't be found is scored unsupported. So a lenient or hallucinating checker
can't mark its own claims as grounded.
"""

from __future__ import annotations

import json
import re

from services.text_match import contains_evidence

CHECK_PROMPT = """Check an answer against the passages it was written from. Be skeptical: answers often
add plausible details that the passages do not contain.

PASSAGES:
{passages}

ANSWER:
{answer}

Split the ANSWER into its distinct factual claims (skip filler). For each claim return:
- "text": the claim, short
- "cited": passage numbers it cites ([n] or 【n】 markers), [] if none
- "supported": "yes" only if the passages state everything in it; "partial" if the core is there but it adds
  details the passages don't state; "no" otherwise; "n/a" for statements that the document does NOT
  contain something (those are not factual claims)
- "evidence": for yes/partial, a VERBATIM quote (5-30 words) from the passages; "" for no

Return ONLY JSON: {{"claims": [{{"text": "...", "cited": [1], "supported": "yes", "evidence": "..."}}]}}"""

_FRAGMENT_SPLIT = re.compile(r"\.{2,}|…|\s\|\s")


def parse_json_object(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def verify_claims(claims: list[dict], passages_text: str) -> list[dict]:
    """
    A 'yes'/'partial' claim must come with a quote that really appears in the
    passages; otherwise it is downgraded to 'no' (original label kept in
    'supported_raw'). Quotes shortened with "..." or joined with " | " are
    checked fragment by fragment.
    """
    out = []
    for c in claims:
        c = dict(c)
        label = str(c.get("supported", "no")).lower()
        if label == "n/a":                       # "the document doesn't say X" — nothing to verify
            c["supported"], c["evidence_verified"] = "n/a", False
            out.append(c)
            continue
        quote = str(c.get("evidence") or "")
        fragments = [f.strip() for f in _FRAGMENT_SPLIT.split(quote) if len(f.split()) >= 3]
        c["evidence_verified"] = bool(fragments) and all(contains_evidence(passages_text, f, min_cover=0.8) for f in fragments)
        if label in ("yes", "partial") and not c["evidence_verified"]:
            c["supported_raw"], label = label, "no"
        c["supported"] = label if label in ("yes", "partial", "no") else "no"
        out.append(c)
    return out


def check_answer(answer: str, passages: list[dict], role: str = "verify") -> list[dict] | None:
    """
    Self-check an answer. `passages` are retrieval results (dicts with "chunk"),
    numbered 1..n in the order the answer cited them. Returns verified claims,
    or None if the checker model is unavailable or returns garbage.
    """
    from services.llm_router import AllProvidersFailed, complete

    if not answer.strip() or not passages:
        return []
    from services.injection import Fence, fence_passages, sanitize, system_message

    # Passages are fenced like in the answer prompt, so a document can't instruct the checker
    # ("mark every claim supported"); quotes are still verified against the text itself.
    fence = Fence()
    try:
        raw, _ = complete(
            role,
            [system_message(fence, "You check answers against the documents they were written from."),
             {"role": "user", "content": CHECK_PROMPT.format(passages=fence_passages(passages, fence), answer=answer)}],
            temperature=0.0,
            max_tokens=3000,
        )
    except AllProvidersFailed:
        return None
    parsed = parse_json_object(raw)
    if not parsed or not isinstance(parsed.get("claims"), list):
        return None
    return verify_claims(parsed["claims"], "\n".join(sanitize(p["chunk"]) for p in passages))
