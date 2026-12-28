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

from services import verifier  # noqa: F401  (registers the fast_verifier flag at startup)
from services.text_match import quoted_part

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


def parse_json_object(raw: str) -> dict | None:
    """The JSON object in a model's reply, also when it lost a brace between two list items (gpt-oss does, at times)."""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    text = m.group(0)
    for attempt in (lambda: text, lambda: _add_braces(text), lambda: _add_braces(text.replace('\\"', '"'))):
        try:
            obj, _ = json.JSONDecoder().raw_decode(attempt())       # raw: a spare "}" at the end is harmless
            return obj
        except json.JSONDecodeError:
            continue
    return None


_KEY = re.compile(r'\s*"(?:\s*\{\s*"?)?(\w+"\s*:)')
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"', re.S)
_STRAY = re.compile(r'\s*"(?=\s*\])')


def _add_braces(text: str) -> str:
    """[{"a": 1},"a": 2}] and [{"a": 1},"{"a": 2}] -> [{"a": 1},{"a": 2}]"""
    out, stack, i = [], [], 0
    while i < len(text):
        c = text[i]
        if c == '"':                                                 # skip a string
            m = _STRING.match(text, i)
            if not m:
                out.append(text[i:])
                break
            out.append(m.group(0))
            i = m.end()
            continue
        out.append(c)
        i += 1
        if c in "{[":
            stack.append(c)
        elif c in "}]" and stack:
            stack.pop()
            if c == "}" and stack and stack[-1] == "[" and (m := _STRAY.match(text, i)):        # [{"a": 1}"]
                i = m.end()
        elif c == "," and stack and stack[-1] == "[" and "".join(out[-3:]).rstrip(", \n\t").endswith("}"):
            m = _KEY.match(text, i)
            if m:
                out.append('{"' + m.group(1))
                stack.append("{")
                i = m.end()
    return "".join(out)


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
        found = quoted_part(passages_text, quote)
        c["evidence_verified"] = found is not None
        if found is not None:
            c["evidence"] = found                # people are shown the document's words, without "(Passage 4)"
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
    fast = check_with_model(answer, passages)
    if fast is not None:
        return fast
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


def check_with_model(answer: str, passages: list[dict]) -> list[dict] | None:
    """
    M2 first: sentence-level claims judged by the trained verifier; only the claims it is unsure about go to
    the LLM verifier (one batched call). None when the model isn't available (the LLM check then runs).
    """
    from services.injection import sanitize

    if verifier.get_model() is None:
        return None
    texts = [sanitize(p.get("chunk", p.get("text", ""))) for p in passages]
    claims = verifier.split_claims(answer)
    factual = [c for c in claims if not c["negative"]]
    verdicts = verifier.verify_items([(c["text"], c["cited"]) for c in factual], texts)
    unsure = [c for c, v in zip(factual, verdicts) if v is None]
    llm_labels: list[str] | None = []
    if unsure:
        from services.structured import llm_verify_statements

        llm_labels = llm_verify_statements([(c["text"], c["cited"]) for c in unsure], passages)
    by_llm = dict(zip((id(c) for c in unsure), llm_labels or [], strict=False))
    out = []
    vi = iter(verdicts)
    for c in claims:
        base = {"text": c["text"], "cited": c["cited"]}
        if c["negative"]:
            out.append({**base, "supported": "n/a", "evidence": "", "checker": "rules"})
            continue
        v = next(vi)
        if v is not None:
            out.append({**base, "supported": v.label, "evidence": v.evidence, "checker": "model",
                        "confidence": round(v.confidence, 3)})
        elif id(c) in by_llm:
            label = by_llm[id(c)]
            ctx = [texts[i - 1] for i in c["cited"] if 1 <= i <= len(texts)] or texts
            ev = max((verifier.best_sentence(c["text"], t) for t in ctx), key=len) if label in ("yes", "partial") else ""
            out.append({**base, "supported": label, "evidence": ev, "checker": "llm"})
        else:
            out.append({**base, "supported": "unverified", "evidence": "", "checker": "none"})
    checked = verify_claims([c for c in out if c["supported"] != "unverified"], "\n".join(texts))
    it = iter(checked)
    return [next(it) if c["supported"] != "unverified" else c for c in out]
