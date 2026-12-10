"""
M1 training data: realistic user messages per intent, in English, Hindi and Hinglish.

For passages sampled from the training corpus (never the benchmark), an LLM writes messages a user of a
document assistant would type, two per intent, including deliberate hard cases (fact questions that use
opinion words, single questions that contain "and"). Small talk is written without a passage. Outputs
training/m1_intent/data/train.jsonl ({"text", "label", "lang", "source"}); the LLM replies are cached so a
rerun resumes.

  LLM_PROVIDERS=gemini,groq python -m training.m1_intent.generate --passages-per-doc 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache" / "generations.json"
OUT = HERE / "data" / "train.jsonl"

LANGS = {
    "en": "English.",
    "hi": "Hindi in Devanagari script, the way Indian professionals really type: technical terms, names and "
          "codes often stay in English (e.g. \"इस report में risk tolerance का क्या मतलब है?\"). Mix fully Hindi and "
          "code-mixed messages.",
    "hinglish": "Hinglish: Hindi written in the Latin alphabet mixed with English (e.g. \"is report mein risk "
                "tolerance ka matlab kya hai?\"), casual spelling (kya/kia, hai/h, nahi/nhi).",
}

DOC_PROMPT = """You are creating training data for an intent classifier in a document assistant. A user has
uploaded a document and chats about it. Here is a passage from it:

<passage>
{passage}
</passage>

Write messages that a real user might send, in {language}
Two messages for EACH intent below. Vary length (3 to 30 words), tone (formal, casual, lowercase, a typo),
and phrasing. Messages should be about this document and passage, but users don't quote it exactly.

Intents:
- "fact": asks for information the document states: a definition, number, rule, reason, purpose, list,
  procedure, who/when/where. HARD CASES to include as fact: questions about what the DOCUMENT recommends,
  considers best/most important, or says one should do ("What does the guide recommend for X?",
  "Which risk does the report call most serious?"), and "why" questions about the document's reasoning.
  ALSO add a third "fact" message: a SHORT follow-up (1-6 words) a user types after an answer, referring
  back to it ("why?", "and the second one?", "who is that?", "what does that mean?", "how much?", "kyun?").
- "opinion": asks for the ASSISTANT'S OWN judgement, evaluation, recommendation or advice ("Do you think X is
  a good idea?", "Which option would you pick?", "Is this policy too strict in your view?", "should I ...?").
- "multi_part": two or more separate questions in one message, or a comparison between two or more things
  ("Compare X and Y", "What is X, and how does it affect Y?", "What's the difference between A and B?").
- "visual": asks for the answer as a diagram, flowchart, chart, timeline, table, mind map or other visual.
- "summary": asks for a summary, overview, key points or the gist of the whole document or a large section.

Return ONLY JSON: {{"fact": ["...", "..."], "opinion": [...], "multi_part": [...], "visual": [...], "summary": [...]}}"""

SMALLTALK_PROMPT = """You are creating training data for an intent classifier in a document assistant (a chat app
where users ask questions about an uploaded document). Write {n} different SMALL TALK messages a user
might send, in {language}

Cover: greetings, thanks, goodbyes, acknowledgements ("ok", "got it", "nice"), reactions, compliments
or complaints about the assistant, and questions about the assistant itself ("who are you", "what can
you do", "how do I use this"). Vary length (1 to 12 words), punctuation, emoji, casing and typos. None of
them may ask about the document's content.

Return ONLY JSON: {{"smalltalk": ["...", ...]}}"""

INTENTS = ("fact", "opinion", "multi_part", "visual", "summary")


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


class StopRun(Exception):
    """Every vetted teacher is rate-limited, or replies turned bad: stop now, resume from the cache tomorrow."""


def _ask(prompt: str, keys: tuple[str, ...], gate) -> dict | None:
    """One call to the pinned teacher. A usable reply is JSON with at least one of `keys` as a list."""
    from services.claim_check import parse_json_object
    from services.llm_router import AllProvidersFailed, complete
    from training.common import call_with_patience

    try:
        raw, _ = call_with_patience(complete, "judge", [{"role": "user", "content": prompt}], temperature=0.9, max_tokens=2500)
    except AllProvidersFailed as e:
        raise StopRun(f"every vetted teacher is rate-limited or down: {e}") from e
    parsed = parse_json_object(raw)
    ok = bool(parsed) and any(isinstance(parsed.get(k), list) and parsed.get(k) for k in keys)
    gate.record(ok)
    if gate.failing():
        raise StopRun("too many unusable replies")
    return parsed if ok else None


def _clean(s: object) -> str | None:
    if not isinstance(s, str):
        return None
    s = " ".join(s.split()).strip().strip('"')
    return s if 1 <= len(s) <= 300 else None


def main() -> None:
    import config  # noqa: F401  (loads .env: the LLM keys)
    from training.common import DEFAULT_TEACHERS, QualityGate, TokenBudget, pin_models
    from training.corpus import passages

    ap = argparse.ArgumentParser()
    ap.add_argument("--passages-per-doc", type=int, default=8)
    ap.add_argument("--smalltalk-calls", type=int, default=4, help="calls per language, 40 messages each")
    ap.add_argument("--max-tokens", type=int, default=500_000, help="hard cap on LLM tokens for this run")
    ap.add_argument("--teachers", default=DEFAULT_TEACHERS, help="vetted models that may write the data, in order")
    args = ap.parse_args()
    print("teachers:", pin_models(args.teachers))
    budget, gate = TokenBudget(args.max_tokens), QualityGate()

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    rows: list[dict] = []
    ps = passages(args.passages_per_doc, seed=1)
    jobs = [(p, lang) for p in ps for lang in LANGS]
    todo = [("doc", p, lang) for p, lang in jobs] + [("smalltalk", str(j), lang) for lang in LANGS for j in range(args.smalltalk_calls)]
    stopped = None
    for i, (kind, item, lang) in enumerate(todo):
        k = _key("doc", item["text"], lang) if kind == "doc" else _key("smalltalk", lang, item)
        if k not in cache and stopped is None:
            try:
                if budget.exhausted():
                    raise StopRun("token budget reached")
                prompt = DOC_PROMPT.format(passage=item["text"], language=LANGS[lang]) if kind == "doc"                     else SMALLTALK_PROMPT.format(n=40, language=LANGS[lang])
                got = _ask(prompt, INTENTS if kind == "doc" else ("smalltalk",), gate)
                if got is not None:
                    cache[k] = got
                    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
            except StopRun as e:
                stopped = str(e)
                print("stopping:", stopped)
        if k not in cache:
            continue
        labels = INTENTS if kind == "doc" else ("smalltalk",)
        for label in labels:
            for t in cache[k].get(label) or []:
                if (t := _clean(t)):
                    rows.append({"text": t, "label": label, "lang": lang, "source": item["doc"] if kind == "doc" else "none"})
        print(f"  {i + 1}/{len(todo)}", flush=True)
    missing = sum((_key("doc", it["text"], lg) if kd == "doc" else _key("smalltalk", lg, it)) not in cache for kd, it, lg in todo)
    print(f"{len(todo) - missing}/{len(todo)} generations cached; {missing} left" + (f" (stopped: {stopped})" if stopped else ""))

    # Exact duplicates (after normalising) keep their first label; anything in the test set or the
    # benchmark is removed so neither can leak into training.
    def norm(s: str) -> str:
        return re.sub(r"[^\wऀ-ॿ]+", " ", s.lower()).strip()

    from training.corpus import ROOT

    held = {norm(json.loads(line)["text"]) for line in (HERE / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()} \
        if (HERE / "data" / "test.jsonl").exists() else set()
    bench = {norm(json.loads(line)["question"]) for line in (ROOT / "evals" / "benchmark" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    seen: set[str] = set()
    kept = []
    for r in rows:
        n = norm(r["text"])
        if n and n not in seen and n not in held and n not in bench:
            seen.add(n)
            kept.append(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    from collections import Counter

    print(len(kept), "examples", dict(Counter(r["label"] for r in kept)), dict(Counter(r["lang"] for r in kept)))


if __name__ == "__main__":
    main()
