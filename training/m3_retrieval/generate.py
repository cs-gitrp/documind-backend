"""
M3 training data: (question, passage) pairs for fine-tuning the retrieval embedder (TRD §7 M3).

1. Passages: prose chunks sampled from the training corpus (never the benchmark), chunked exactly like the app.
2. Questions: a vetted LLM writes two questions per passage that the passage answers: one specific, one in
   everyday words that avoids the passage's distinctive terms (the case a plain embedder misses).
3. Hard negatives: for each question, the BM25 top hit among ALL chunks of the same document that isn't the
   passage or a chunk overlapping it (neighbours share 128 characters, so they may hold the same answer).

Three whole documents are held out for validation, so the score is about new documents, not new questions on
seen passages. Validation retrieval is over every chunk of those documents, like the app's search.

Writes training/m3_retrieval/data/{train.jsonl, val.jsonl, val_corpus.jsonl}.

  LLM_PROVIDERS=groq,gemini,openrouter python -m training.m3_retrieval.generate --train-per-doc 40 --val-per-doc 25
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
DATA = HERE / "data"
VAL_DOCS = ["p970.pdf", "NIST.SP.800-61r3.pdf", "pg1661.txt"]      # tax tables, security procedures, a novel

PROMPT = """Here is a passage from a document someone is reading:

<passage>
{passage}
</passage>

Write 2 questions this person might type into a search box that THIS passage answers:
1. A specific question about a fact, rule, number or step in it.
2. The same kind of question in everyday words, the way someone who hasn't read the passage would ask it:
   do not reuse its distinctive terms, names or phrases.
Each question: 5-20 words, answerable from the passage alone, no "according to the passage".

Return ONLY JSON: {{"questions": ["...", "..."]}}"""


class Cache:
    """Questions per passage id, saved as the run goes (a stopped run resumes from here)."""

    def __init__(self) -> None:
        self.path = CACHE / "questions.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def save(self) -> None:
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def all_chunks(doc: str) -> list[dict]:
    """Every chunk of a document as the app indexes it ({"id", "doc", "page", "text"}), prose or not."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from training.corpus import _pages

    splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
    out = []
    for p, page in enumerate(_pages(doc)):
        for c in splitter.split_text(page):
            text = " ".join(c.split())
            out.append({"id": _key(doc, text), "doc": doc, "page": p + 1, "text": text})
    return out


def _overlaps(a: str, b: str) -> bool:
    """Neighbouring chunks share up to 128 characters: treat a shared 60-character run as the same text."""
    return any(a[i:i + 60] in b for i in range(0, max(1, len(a) - 60), 30))


def hard_negative(question: str, positive: dict, chunks: list[dict], bm25) -> dict | None:
    import numpy as np

    scores = bm25.get_scores(_tokens(question))
    for i in np.argsort(-scores)[:20]:
        c = chunks[int(i)]
        if c["id"] != positive["id"] and not _overlaps(positive["text"], c["text"]) and len(c["text"]) > 200:
            return c
    return None


def _questions(passage: str, gate) -> list[str] | None:
    from services.claim_check import parse_json_object
    from services.llm_router import AllProvidersFailed, complete
    from training.common import call_with_patience
    from training.m2_verifier.generate import StopRun

    try:
        raw, _ = call_with_patience(complete, "rewrite", [{"role": "user", "content": PROMPT.format(passage=passage)}],
                                    temperature=0.7, max_tokens=600)
    except AllProvidersFailed as e:
        raise StopRun(f"every vetted teacher is rate-limited or down: {e}") from e
    qs = [q.strip() for q in (parse_json_object(raw) or {}).get("questions", []) if isinstance(q, str)]
    low = passage.lower()
    qs = [q for q in qs if 4 <= len(q.split()) <= 25 and q.lower().rstrip("?") not in low and "passage" not in q.lower()]
    gate.record(len(qs) >= 1)
    if gate.failing():
        raise StopRun("too many unusable question replies")
    return qs or None


def main() -> None:
    from rank_bm25 import BM25Okapi

    import config  # noqa: F401  (loads .env: the LLM keys)
    from training.common import DEFAULT_TEACHERS, QualityGate, TokenBudget, pin_models
    from training.corpus import SOURCES, passages
    from training.m2_verifier.generate import StopRun

    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-doc", type=int, default=40)
    ap.add_argument("--val-per-doc", type=int, default=25)
    ap.add_argument("--max-tokens", type=int, default=600_000, help="hard cap on LLM tokens for this run")
    ap.add_argument("--teachers", default=DEFAULT_TEACHERS)
    args = ap.parse_args()
    print("teachers:", pin_models(args.teachers))
    budget, gate = TokenBudget(args.max_tokens), QualityGate()
    cache = Cache()

    train_docs = [d for d in SOURCES if d not in VAL_DOCS]
    chunks = {d: all_chunks(d) for d in SOURCES}
    bm25 = {d: BM25Okapi([_tokens(c["text"]) for c in cs]) for d, cs in chunks.items()}
    ids = {d: {c["text"]: c for c in cs} for d, cs in chunks.items()}
    sample = passages(args.train_per_doc, seed=3, docs=train_docs) + passages(args.val_per_doc, seed=3, docs=VAL_DOCS)

    train, val, stopped = [], [], None
    for n, p in enumerate(sample):
        positive = ids[p["doc"]].get(p["text"])
        if positive is None:                                 # sampled from prose chunks: always present
            continue
        key = positive["id"]
        try:
            if stopped is None and key not in cache.data:
                if budget.exhausted():
                    raise StopRun("token budget reached")
                cache.data[key] = _questions(p["text"], gate)
                if n % 10 == 0:
                    cache.save()
                    print(f"{n}/{len(sample)} passages, {budget.spent():,} tokens")
        except StopRun as e:
            stopped = str(e)
            print("stopping:", stopped)
        for q in cache.data.get(key) or []:
            if p["doc"] in VAL_DOCS:
                val.append({"query": q, "positive_id": key, "doc": p["doc"]})
            else:
                neg = hard_negative(q, positive, chunks[p["doc"]], bm25[p["doc"]])
                if neg is not None:
                    train.append({"query": q, "positive": positive["text"], "negative": neg["text"], "doc": p["doc"]})
    cache.save()

    DATA.mkdir(parents=True, exist_ok=True)
    write = lambda name, rows: (DATA / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")  # noqa: E731
    write("train.jsonl", train)
    write("val.jsonl", val)
    write("val_corpus.jsonl", [c for d in VAL_DOCS for c in chunks[d]])
    print(f"train {len(train)} pairs from {len(train_docs)} docs; val {len(val)} questions over "
          f"{sum(len(chunks[d]) for d in VAL_DOCS)} chunks of {len(VAL_DOCS)} held-out docs"
          + (f"; STOPPED EARLY ({stopped}): rerun to resume from the cache" if stopped else ""))


if __name__ == "__main__":
    main()
