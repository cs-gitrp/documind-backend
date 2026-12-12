"""
Extra M2 training pairs that need no LLM: sentences copied from a passage (supported), and the same kind of sentence
with one thing wrong (not supported).

The LLM-written pairs forbid word-for-word claims, so the first model learned that a sentence copied from its own passage
is suspicious: it confidently rejected 38 of 369 of them, and the app deletes what is rejected.

  python -m training.m2_verifier.augment      -> data/augmented.jsonl.gz, data/held.jsonl.gz

`held` comes from four documents that give no training pair, so it measures sentences from unseen documents.
"""

from __future__ import annotations

import gzip
import json
import random
import re
from collections import Counter
from pathlib import Path

from training.m2_verifier.train import DATA, split

HELD = ["p970.pdf", "NIST.SP.800-61r3.pdf", "pg1661.txt", "nasa-20230014877.pdf"]
TRAIN = ["FAR.pdf", "20170001761.pdf", "nasa-20170005884.pdf", "1342-0.txt", "p501.pdf", "NIST.CSWP.01162020.pdf", "CDOC-110hdoc50.pdf",
         "10050-medicare-and-you.pdf", "nasa-20170011268.pdf", "financial-stability-report-20241122.pdf", "are-you-ready-guide.pdf"]
SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"“])')
LEAD = re.compile(r"^(However|Therefore|Also|In addition|Moreover|For example|Thus|Finally|Similarly),?\s+", re.I)
WINDOW = 60                     # characters: a passage sharing this much with a test passage isn't used


def _flat(s: str) -> str:
    return " ".join(s.split())


def _sentences(passage: str) -> list[str]:
    """Whole sentences: not the first or last, which the passage's edge may cut."""
    return [_flat(x) for x in SENTENCE.split(passage)[1:-1] if 7 <= len(x.split()) <= 40 and x.rstrip().endswith((".", "!", "?"))]


def _names(passage: str) -> list[str]:
    return re.findall(r"(?<=[a-z,] )[A-Z][a-z]+(?: [A-Z][a-z]+)+", passage)


def _negated(s: str) -> str | None:
    if re.search(r"\bnot\b|n't|\bno\b|\bnever\b", s):
        out = re.sub(r"\b(is|are|was|were|does|do|did|must|may|can|will|should) not\b", r"\1", s, count=1)
    else:
        out = re.sub(r"\b(is|are|was|were|must|will|should|can)\b", r"\1 not", s, count=1)
    return out if out != s else None


def _other_number(s: str) -> str | None:
    """The sentence with its first quantity changed by a believable amount, written the way it was."""
    from services.consistency import _numbers

    if not _numbers(s):
        return None
    num = _numbers(s)[0]
    bare = num.rstrip("%")
    m = next((m for m in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?", s) if m.group(0).replace(",", "") == bare), None)
    if m is None:
        return None
    v, places = float(bare), len(bare.partition(".")[2])
    if places == 0 and 1600 <= v <= 2100 and "," not in m.group(0):
        new = v + 3                                              # a year
    else:
        new = v * 1.4 if not num.endswith("%") or v * 1.4 < 100 else v * 0.6
        if round(new, places) == v:
            new = v + 1
    text = f"{new:{',' if ',' in m.group(0) else ''}.{places}f}"
    return s[:m.start()] + text + s[m.start() + len(m.group(0)):]


def pairs(doc: str, n: int, rng: random.Random, avoid: set[str]) -> list[dict]:
    from evals.consistency.run import document_chunks

    passages = [_flat(c["chunk"]) for c in document_chunks(doc)]
    every = [(i, s) for i, p in enumerate(passages) for s in _sentences(p)]
    names = [e for p in passages for e in _names(p)]
    out: list[dict] = []
    if len(every) < 20:
        return out

    def add(claim: str | None, label: str, kind: str, passage: str) -> None:
        if claim:
            out.append({"claim": claim, "passage": passage, "label": label, "kind": kind, "doc": doc})

    order, used = list(range(len(passages))), 0
    rng.shuffle(order)
    for i in order:
        p = passages[i]
        ss = _sentences(p)
        if len(ss) < 2 or any(p[j:j + WINDOW] in avoid for j in range(max(1, len(p) - WINDOW))):
            continue
        used += 1
        add(rng.choice(ss), "yes", "verbatim", p)
        s, r = rng.choice(ss), rng.random()
        short = LEAD.sub("", s).rstrip(".")
        if r < 0.35:
            add(short, "yes", "trimmed", p)
        elif r < 0.6:
            k = ss.index(s)
            add(f"{s} {ss[k + 1]}" if k + 1 < len(ss) else None, "yes", "two sentences", p)
        elif r < 0.8:
            add(f"The document states that {short}.", "yes", "reported", p)
        else:
            w = s.split()
            a = rng.randrange(0, max(1, len(w) // 3))
            add(" ".join(w[a:a + max(6, int(len(w) * 0.65))]).rstrip(".,;"), "yes", "fragment", p)
        add(next((x for x in map(_other_number, ss) if x), None), "no", "number changed", p)
        add(_negated(rng.choice(ss)), "no", "negated", p)
        mine, others = _names(s), [e for e in names if e not in p]
        add(s.replace(mine[0], rng.choice(others), 1) if mine and others else None, "no", "name swapped", p)
        far = [t for j, t in rng.sample(every, min(12, len(every))) if abs(j - i) > 2 and t not in p]
        add(far[0] if far else None, "no", "other passage", p)
        if used == n:
            break
    return out


def main() -> None:
    rng = random.Random(7)
    parts = split()
    scored = [_flat(r["passage"]) for k in ("val", "test") for r in parts[k]]
    avoid = {p[i:i + WINDOW] for p in scored for i in range(0, max(1, len(p) - WINDOW), WINDOW // 2)}
    for name, docs, n, skip in (("augmented", TRAIN, 110, avoid), ("held", HELD, 60, set())):
        rows = [r for d in docs for r in pairs(d, n, rng, skip)]
        with gzip.open(DATA / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            f.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
        print(name, len(rows), dict(Counter((r["kind"], r["label"]) for r in rows)))


def load_extra(name: str) -> list[dict]:
    path: Path = DATA / f"{name}.jsonl.gz"
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    main()
