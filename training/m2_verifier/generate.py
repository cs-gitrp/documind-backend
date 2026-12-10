"""
M2 training data: (claim, passage) pairs labelled by the app's LLM verifier.

1. Claims: for passages sampled from the training corpus (never the benchmark), an LLM writes claims of
   mixed faithfulness, like an answer would contain: faithful paraphrases, claims that add an unstated
   detail, and wrong ones (changed number, swapped entity, negation, plausible but absent). Some faithful
   claims are also paired with a different passage of the same document (an answer citing the wrong
   passage).
2. Labels: every pair is labelled by the production verifier (services.structured.llm_verify_statements: the
   "verify" prompt, then the evidence quote is checked against the passage; an unverifiable "yes" becomes
   "no"). The model learns these labels; agreement with them is the headline metric.

Writes training/m2_verifier/data/pairs.jsonl ({"claim", "passage", "label", "design", "doc", "pid"}).

  LLM_PROVIDERS=groq,openrouter,gemini python -m training.m2_verifier.generate --passages-per-doc 16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
OUT = HERE / "data" / "pairs.jsonl"

CLAIMS_PROMPT = """You are creating test data for a fact-checking model. Here is a passage from a document:

<passage>
{passage}
</passage>

Write 9 short claims (one sentence each, 8-35 words) of the kind an AI assistant might write when
answering a question about this passage. Do not copy sentences verbatim; paraphrase like an answer would.
- 3 "supported": fully stated by the passage (one may combine two facts from it).
- 2 "partial": the core is in the passage, but add ONE specific detail it does not state (a number, a
  reason, a scope, a date).
- 4 "unsupported", one of each: a changed number or date; a swapped entity, role or condition; a negation
  or reversed meaning; a plausible statement on the same topic that the passage does not contain.

Return ONLY JSON: {{"claims": [{{"text": "...", "design": "supported" | "partial" | "unsupported"}}]}}"""


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


class Cache:
    def __init__(self, name: str) -> None:
        self.path = CACHE / f"{name}.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def save(self) -> None:
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")


class StopRun(Exception):
    """Every vetted teacher is rate-limited, or replies turned bad: stop now, resume from the cache tomorrow."""


def _claims(passage: str, gate) -> list[dict] | None:
    from services.claim_check import parse_json_object
    from services.llm_router import AllProvidersFailed, complete
    from training.common import call_with_patience

    try:
        raw, _ = call_with_patience(complete, "rewrite", [{"role": "user", "content": CLAIMS_PROMPT.format(passage=passage)}],
                                    temperature=0.8, max_tokens=2500)
    except AllProvidersFailed as e:
        raise StopRun(f"every vetted teacher is rate-limited or down: {e}") from e
    parsed = parse_json_object(raw) or {}
    out = [c for c in parsed.get("claims", []) if isinstance(c, dict) and isinstance(c.get("text"), str)
           and c.get("design") in ("supported", "partial", "unsupported")]
    gate.record(len(out) >= 6)
    if gate.failing():
        raise StopRun("too many unusable claim replies")
    return out if len(out) >= 6 else None


def _label(claims: list[str], passage: str, gate) -> list[dict] | None:
    """
    The production verifier's labels, each with the teacher model that gave it ({"label", "teacher"});
    None (skip this passage) for one unusable reply. Repeated failures, which is also what every teacher
    being rate-limited looks like, stop the run.
    """
    import time

    from services import llm_router
    from services.structured import llm_verify_statements

    before = dict(llm_router.usage)
    labels = None
    for wait in (65, 130, None):      # None back = rate-limited or unreadable: wait out the per-minute limits
        labels = llm_verify_statements([(c, [1]) for c in claims], [{"chunk": passage}])
        if labels is not None or wait is None:
            break
        print(f"  verifier gave no labels; waiting {wait}s")
        time.sleep(wait)
    served = [k for k, n in llm_router.usage.items() if n > before.get(k, 0)]
    gate.record(labels is not None)
    if gate.failing():
        raise StopRun("the verifier keeps failing (rate limits or unreadable replies)")
    teacher = served[-1] if served else "unknown"
    return [{"label": lab, "teacher": teacher} for lab in labels] if labels is not None else None


def main() -> None:
    import config  # noqa: F401  (loads .env: the LLM keys)
    from training.common import DEFAULT_TEACHERS, QualityGate, TokenBudget, pin_models
    from training.corpus import passages

    ap = argparse.ArgumentParser()
    ap.add_argument("--passages-per-doc", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=500_000, help="hard cap on LLM tokens for this run")
    ap.add_argument("--teachers", default=DEFAULT_TEACHERS, help="vetted models that may write and label the data, in order")
    args = ap.parse_args()
    print("teachers:", pin_models(args.teachers))
    budget, gate = TokenBudget(args.max_tokens), QualityGate()

    ps = passages(args.passages_per_doc, seed=2)
    for p in ps:
        p["pid"] = _key(p["doc"], p["text"])
    claims_cache, label_cache = Cache("claims"), Cache("labels")
    rng = random.Random(0)
    by_doc: dict[str, list[dict]] = {}
    for p in ps:
        by_doc.setdefault(p["doc"], []).append(p)

    rows, stopped = [], None
    for i, p in enumerate(ps):
        try:
            if stopped is None and p["pid"] not in claims_cache.data:
                if budget.exhausted():
                    raise StopRun("token budget reached")
                got = _claims(p["text"], gate)
                if got is not None:
                    claims_cache.data[p["pid"]] = got
                    claims_cache.save()
            if p["pid"] not in claims_cache.data:
                continue
            claims = claims_cache.data[p["pid"]]
            own = [c["text"] for c in claims]
            if stopped is None and any(_key(c, p["text"]) not in label_cache.data for c in own):
                labels = _label(own, p["text"], gate)
                if labels is None:
                    continue
                for c, lab in zip(own, labels, strict=False):
                    label_cache.data[_key(c, p["text"])] = lab
                label_cache.save()
            pairs = [(c["text"], p, c["design"]) for c in claims]
            # One faithful claim, cited against another passage of the same document.
            others = [o for o in by_doc[p["doc"]] if o["pid"] != p["pid"]]
            faithful = [c["text"] for c in claims if c["design"] == "supported"]
            if others and faithful:
                claim, other = rng.choice(faithful), rng.choice(others)
                pairs.append((claim, other, "wrong_passage"))
                k = _key(claim, other["text"])
                if stopped is None and k not in label_cache.data:
                    labels = _label([claim], other["text"], gate)
                    if labels:
                        label_cache.data[k] = labels[0]
                        label_cache.save()
        except StopRun as e:
            stopped = str(e)
            print("stopping:", stopped)
            continue
        for claim, passage, design in pairs:
            k = _key(claim, passage["text"])
            if k in label_cache.data:
                got = label_cache.data[k]
                rows.append({"claim": " ".join(claim.split()), "passage": passage["text"], "label": got["label"],
                             "teacher": got["teacher"],
                             "design": design, "doc": passage["doc"], "pid": passage["pid"]})
        print(f"  {i + 1}/{len(ps)}", flush=True)
    done = sum(p["pid"] in claims_cache.data for p in ps)
    print(f"{done}/{len(ps)} passages have claims" + (f" (stopped: {stopped})" if stopped else ""))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    from collections import Counter

    print(len(rows), "pairs", dict(Counter(r["label"] for r in rows)),
          "design->label", dict(Counter(f"{r['design']}->{r['label']}" for r in rows)))


if __name__ == "__main__":
    main()
