"""
2.1 cross-document compare (PLAN-2.1 B1): how two documents differ, each side cited in its own document.

    rows = compare(a_chunks, b_chunks, "Policy 2025.pdf", "Policy 2026.pdf")

1. Pair passages. Both documents' passages are embedded with the same model (whatever their indexes use) and
   each passage is matched to its closest passage in the other document. A pair whose sentences all appear on
   the other side (allowing for shifted chunk boundaries) says the same thing and is skipped; a passage with no
   close match is a candidate "only in A / only in B". With a topic, the passages closest to the topic are used.
2. Compare. The kept pairs go to the model in small batches through services/structured.py: rows of topic,
   what A says, what B says, and the difference. Passages 1..k are A's, k+1..n are B's.
   A passage of a long file often ends one section and starts the next, so each section-sized piece is matched too.
3. Check. A side may only cite its own document's passages; a side left without valid cites, or judged
   unsupported by the verifier, takes its row with it. A "B doesn't cover this" row gets a second look against
   B's closest passages: dropped when B says the same, turned into a difference (both sides cited) when B says
   something else about it, kept with the closest B passage attached otherwise, so the reader can see what was
   checked. Last, a difference whose two sides state the same facts in other words ("48 hours", "two days") goes.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from services import jobs
from services import version_diff as vd
from services.structured import Cited, StructuredError, generate

logger = logging.getLogger(__name__)

MAX_PASSAGES = 400        # per document considered for pairing (evenly spread beyond this)
PAIR_MIN = 0.55           # cosine similarity for "these passages are about the same thing"
ALONE_MAX = 0.42          # below this a passage has no counterpart (a candidate one-sided row)
RETRY_WAIT = 65           # seconds: free models' per-minute limits clear within a minute
CLOSEST = 3               # passages of the other document a one-sided claim is checked against
SAME_AS = 0.86            # a one-sided claim this close to a passage on the other side is covered there
TOGETHER = 14             # two documents with this few passages between them are compared whole, in one call
MAX_PAIRS = 30            # pairs sent to the model (most similar first, then in reading order)
MAX_ALONE = 4             # one-sided candidates per document
BATCH = 8                 # pairs per model call, at most
BATCH_CHARS = 8000        # passage text per model call, at most: Groq's free tier refuses a request whose prompt and
                          # answer budget pass 8,000 tokens, and a reasoning model with a long prompt spent its whole
                          # answer budget thinking (14 Dec: whole parts of a long file came back empty). Not smaller:
                          # at 4,000 the queue found 36 of 39 on the long file but invented 9 rows (35 and 0 at 8,000):
                          # seeing less of each document, the model called sections missing that sit in another call
TOPIC_K = 6               # passages per document for a topic comparison


class Side(Cited):
    text: str = Field(description="what this document says on the topic, in one or two short sentences")


class Row(BaseModel):
    topic: str = Field(description="2-6 words naming what is compared")
    kind: Literal["differs", "only_a", "only_b"] = Field(
        description="differs: both cover it but say different things; only_a / only_b: just one document covers it")
    a: Side | None = Field(default=None, description="document A's position, citing ONLY A's passages; null for only_b")
    b: Side | None = Field(default=None, description="document B's position, citing ONLY B's passages; null for only_a")
    difference: str = Field(description="one plain sentence: what differs and why it matters")


class Comparison(BaseModel):
    rows: list[Row] = Field(default_factory=list)


TASK = """Compare two documents. Passages {a_range} are from document A ("{a_name}"); passages {b_range} are from
document B ("{b_name}").{topic_line}
Write one row per point where they DIFFER: different numbers, dates, duties, conditions, scope, parties or facts,
or a point only one of them covers. Do NOT write rows for points where they say the same thing in other words.
Skip how the documents are built (contents, appendices, figures, acknowledgements, what kind of document it is).
Each side cites only its own document's passages (A: {a_range}; B: {b_range}). Quote numbers and dates exactly.
In "text" and "difference", call the documents by their names ("{a_name}", "{b_name}"), never "A", "B" or
"Document A": readers may see them in the other order."""


# ── Passages ─────────────────────────────────────────────────────────────

def _spread(chunks: list[dict], n: int) -> list[dict]:
    if len(chunks) <= n:
        return chunks
    step = len(chunks) / n
    return [chunks[int(i * step)] for i in range(n)]


def _embed(texts: list[str]) -> np.ndarray:
    from services.embeddings import get_model

    return get_model().encode(texts) if texts else np.zeros((0, 384), dtype=np.float32)


def _sentences(text: str) -> list[str]:
    return [u.key for u in vd.units({1: text}) if len(u.key) > 12]


def _same(a: list[dict], ia: int, b: list[dict], ib: int) -> bool:
    """Every sentence of each passage appears around its match on the other side (chunk boundaries shift)."""
    def around(chs: list[dict], i: int) -> str:
        return " ".join(chs[j]["chunk"] for j in (i - 1, i, i + 1) if 0 <= j < len(chs))
    sa, sb = _sentences(a[ia]["chunk"]), _sentences(b[ib]["chunk"])
    wa, wb = re.sub(r"[^\w]+", "", around(a, ia).lower()), re.sub(r"[^\w]+", "", around(b, ib).lower())
    # a sentence cut at a chunk edge is still a substring of the other side's text, so every sentence must be there
    return all(s in wb for s in sa) and all(s in wa for s in sb)


PIECE_MIN_CHARS = 120     # a piece shorter than this (a heading, a list item) joins the text after it
PIECE_MAX_CHARS = 500     # a longer paragraph is cut between sentences


def _pieces(text: str) -> list[str]:
    """A passage cut into section-sized pieces: its paragraphs, short ones joined to the next, long ones cut between
    sentences. Text with no line breaks (many PDFs) is cut between sentences alone."""
    paras = [" ".join(p.split()) for p in text.splitlines() if p.strip()]
    out: list[str] = []
    for p in paras:
        if len(p) <= PIECE_MAX_CHARS:
            out.append(p)
            continue
        cur = ""
        for s in vd._SENT_END.split(p):
            if cur and len(cur) + len(s) > PIECE_MAX_CHARS:
                out.append(cur)
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if cur:
            out.append(cur)
    merged: list[str] = []
    pending = ""                    # short text (a heading) waiting for what comes after it
    for p in out:
        p = f"{pending} {p}".strip()
        if len(p) < PIECE_MIN_CHARS and (len(p) < 40 or p[-1] not in ".!?;:)"):       # a heading, not a short paragraph
            pending = p
            continue
        merged.append(p)
        pending = ""
    if pending:                     # a short tail joins the piece before it
        if merged:
            merged[-1] = f"{merged[-1]} {pending}"
        else:
            merged.append(pending)
    return merged


class Pieces:
    """Every passage's pieces, embedded once: `owner[k]` is the index of the passage piece k comes from."""

    def __init__(self, chunks: list[dict]):
        cut = [(i, p) for i, c in enumerate(chunks) for p in _pieces(c["chunk"])]
        self.owner = np.array([i for i, _ in cut], dtype=int)
        self.split = len(cut) > len(chunks)          # some passage holds more than one piece
        self.vecs = _embed([p for _, p in cut])

    def passage_scores(self, q: np.ndarray, n: int) -> np.ndarray:
        """Each of the n passages' best piece similarity to the vector q."""
        out = np.full(n, -1.0, dtype=np.float32)
        if len(self.owner):
            np.maximum.at(out, self.owner, self.vecs @ q)
        return out


def _piece_pairs(pa: Pieces, pb: Pieces) -> list[tuple[int, int, float]]:
    """Passage pairs (ia, ib, similarity) holding two pieces that match: one is the other's closest at PAIR_MIN or more,
    or each is the other's closest at ALONE_MAX or more (rewritten text scores low, but a one-way weak match is
    usually a piece with no counterpart picking the least bad). Nothing when no passage holds more than one piece:
    the passage pairing already covers that."""
    if not len(pa.owner) or not len(pb.owner) or not (pa.split or pb.split):
        return []
    sim = pa.vecs @ pb.vecs.T
    to_b, to_a = sim.argmax(axis=1), sim.argmax(axis=0)
    best: dict[tuple[int, int], float] = {}
    for x, y in [(x, int(to_b[x])) for x in range(len(pa.owner))] + [(int(to_a[y]), y) for y in range(len(pb.owner))]:
        s = float(sim[x, y])
        if s >= PAIR_MIN or (s >= ALONE_MAX and int(to_b[x]) == y and int(to_a[y]) == x):
            key = (int(pa.owner[x]), int(pb.owner[y]))
            best[key] = max(best.get(key, 0.0), s)
    return [(i, j, s) for (i, j), s in best.items()]


def pairs(a: list[dict], b: list[dict], va: np.ndarray, vb: np.ndarray,
          pieces: tuple[Pieces, Pieces] | None = None, cap: int | None = MAX_PAIRS
          ) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """(differing pairs (ia, ib, similarity), A-only indexes, B-only indexes). With a cap, only that many pairs: the most
    alike, in reading order."""
    if not len(a) or not len(b):
        return [], list(range(len(a)))[:MAX_ALONE], list(range(len(b)))[:MAX_ALONE]
    sim = va @ vb.T
    best_b, best_a = sim.argmax(axis=1), sim.argmax(axis=0)
    out, seen = [], set()
    for ia, ib in enumerate(best_b):
        for i, j in ((ia, int(ib)), (int(best_a[int(ib)]), int(ib))):
            if (i, j) in seen or sim[i, j] < PAIR_MIN:
                continue
            seen.add((i, j))
            if not _same(a, i, b, j):
                out.append((i, j, float(sim[i, j])))
    for jb, ia in enumerate(best_a):              # B passages whose best A match isn't mutual
        if (int(ia), jb) not in seen and sim[int(ia), jb] >= PAIR_MIN and not _same(a, int(ia), b, jb):
            seen.add((int(ia), jb))
            out.append((int(ia), jb, float(sim[int(ia), jb])))
    # Somewhat alike (between ALONE_MAX and PAIR_MIN) is neither a match nor alone: compare it with its closest passage.
    # Left out, the model never saw it and reported "only A covers this" about what it says.
    in_a, in_b = {i for i, _ in seen}, {j for _, j in seen}
    weak = [(i, int(best_b[i])) for i in range(len(a)) if i not in in_a and sim[i].max() >= ALONE_MAX]
    weak += [(int(best_a[j]), j) for j in range(len(b)) if j not in in_b and sim[:, j].max() >= ALONE_MAX]
    out += [(i, j, float(sim[i, j])) for i, j in dict.fromkeys(weak) if not _same(a, i, b, j)]
    alone_a = [i for i in range(len(a)) if sim[i].max() < ALONE_MAX][:MAX_ALONE]
    alone_b = [j for j in range(len(b)) if sim[:, j].max() < ALONE_MAX][:MAX_ALONE]
    # A passage can end one section and start the next. Matched as a whole it has one best partner, and its other
    # section was never compared (long files, 12 Dec 2026: "legal help" sat beside the release notes). Match each
    # section-sized piece too, and pair the passages their pieces point at.
    have = {(i, j) for i, j, _ in out} | seen
    for i, j, s in _piece_pairs(*(pieces or (Pieces(a), Pieces(b)))):
        if (i, j) not in have and not _same(a, i, b, j):
            have.add((i, j))
            out.append((i, j, s))
    return _strongest(out, cap), alone_a, alone_b


def _pack(found: list[tuple[int, int, float]], a: list[dict], b: list[dict]) -> list[list[tuple[int, int, float]]]:
    """The pairs, in reading order, cut into model calls of at most BATCH pairs and BATCH_CHARS of passage text (each
    passage counted once per call). A pair bigger than the budget on its own still gets a call."""
    out: list[list[tuple[int, int, float]]] = []
    cur: list[tuple[int, int, float]] = []
    seen: set[tuple[str, int]] = set()
    size = 0
    for i, j, s in found:
        extra = sum(len(c["chunk"]) for key, c in ((("a", i), a[i]), (("b", j), b[j])) if key not in seen)
        if cur and (len(cur) >= BATCH or size + extra > BATCH_CHARS):
            out.append(cur)
            cur, seen, size = [], set(), 0
            extra = len(a[i]["chunk"]) + len(b[j]["chunk"])
        cur.append((i, j, s))
        seen |= {("a", i), ("b", j)}
        size += extra
    return out + ([cur] if cur else [])


def _strongest(found: list[tuple[int, int, float]], cap: int | None) -> list[tuple[int, int, float]]:
    """The cap most alike pairs (all with no cap), in reading order."""
    top = sorted(found, key=lambda p: -p[2])[:cap] if cap is not None else found
    return sorted(top, key=lambda p: (p[0], p[1]))


# ── Comparing ────────────────────────────────────────────────────────────

def _cite(c: dict, doc: str) -> dict:
    return {"doc": doc, "chunk_id": c["chunk_id"], "page": c["page"]}


def _flat(text: str) -> str:
    return re.sub(r"[^\w]+", "", text.lower())


def _changed(chunks: list[dict], other_text: str) -> list[vd.Unit]:
    """Sentences of these passages that appear nowhere in the other document (exact text, any spacing/case)."""
    out, seen = [], set()
    for c in chunks:
        for u in vd.units({c["page"]: c["chunk"]}):
            if len(u.key) > 12 and u.key not in other_text and u.key not in seen:
                seen.add(u.key)
                out.append(u)
    return out


def _quoted(changed: list[vd.Unit], side: dict | None) -> list[vd.Unit]:
    """The changed sentences this side's quote is made of, or all of them when the quote matches none."""
    if not side or not changed:
        return changed
    mine: list[vd.Unit] = []
    for q in (u for u in vd.units({1: side.get("text") or ""}) if len(u.key) > 12):   # quotes may leave words out
        best = max(changed, key=lambda u: vd.similarity(q, u))
        if vd.similarity(q, best) >= vd.PAIR_MIN and best not in mine:
            mine.append(best)
    return mine or changed


QUOTE_MIN = 0.45          # content words shared (F1) for a model's wording to stand for a run of the passage's sentences
QUOTE_SPAN = 3            # sentences in that run, at most
_FILLER = frozenset("the a an and or of to in on at for from by with is are was were be been it its this that these "
                    "those there their they we you your our us as".split())


_BULLET = re.compile(r"\s*(?:[•▪●◦]|;)\s*")


def _content(text: str) -> set[str]:
    """Words that carry the meaning, in a base form: "months" and "month", "guaranteed" and "guarantee" agree."""
    return {re.sub(r"(ing|es|ed|s|e)$", "", w) if len(w) > 4 else w
            for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in _FILLER}


def _overlap(a: set[str], b: set[str]) -> float:
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}
_FACT = re.compile(r"\d+(?:[.,]\d+)*|\b(?:" + "|".join(_NUMBER_WORDS) + r"|thirty|forty|fifty|hundred|thousand|million|"
                   r"half|fortnight|minutes?|hours?|days?|weeks?|months?|years?|percent)\b", re.I)


def _facts(text: str) -> set[str]:
    """The numbers and amounts of time a statement gives, spelled one way: "two weeks" and "2 week" agree."""
    out = set()
    for m in _FACT.findall(text.lower()):
        w = m.rstrip("s") if m.isalpha() and m not in ("days",) else m
        out.add(_NUMBER_WORDS.get(w, "day" if w == "days" else w))
    return out


def _verbatim(text: str, chunks: list[dict], other: str = "") -> str | None:
    """What a side shows as the document's words, taken from the document: the text itself when the cited passages
    hold it word for word, else the run of their sentences closest to it (models paraphrase what they quote), else
    None when nothing there is close. The run must keep the numbers and amounts of time that set this side apart from
    the `other` side's text: the closest sentence to "recordings arrive within a month" was "Will talks be
    recorded?", which drops the very thing that differs (15 Dec)."""
    if any(_flat(text) in _flat(c["chunk"]) for c in chunks):
        return text
    must = _facts(text) - _facts(other)
    q, best, score = _content(text), None, 0.0
    for c in chunks:
        us = vd.units({c["page"]: c["chunk"]})
        runs = [" ".join(u.text for u in us[i:j]) for i in range(len(us)) for j in range(i + 1, min(i + QUOTE_SPAN, len(us)) + 1)]
        runs += [p for u in us for p in _BULLET.split(u.text) if len(p) > 20 and p != u.text]   # one item of a long list
        for run in runs:
            if (s := _overlap(q, _content(run))) > score and must <= _facts(run):
                best, score = run.strip(), s
    return best if score >= QUOTE_MIN else None


def _side(text: str, support: str, chunks: list[dict], doc: str, other: str = "") -> dict:
    """A row's side: the cited passages' own sentences when they can be found (`quoted`), the model's words otherwise.
    `other`: the row's other side, whose numbers don't count as this side's."""
    own = _verbatim(text, chunks, other)
    return {"text": own or text, "quoted": own is not None, "support": support, "cites": [_cite(c, doc) for c in chunks]}


def _shared(chunks: list[dict], other_text: str) -> float:
    keys = [u.key for c in chunks for u in vd.units({1: c["chunk"]}) if len(u.key) > 12]
    return sum(k in other_text for k in keys) / len(keys) if keys else 0.0


HINT_MAX = 12


def _hints(a: list[dict], b: list[dict], a_text: str, b_text: str) -> str:
    """For near-copies (most sentences shared), the sentences only one side has: a checklist for the model."""
    if _shared(a, b_text) < 0.5 and _shared(b, a_text) < 0.5:
        return ""
    ca, cb = _changed(a, b_text)[:HINT_MAX], _changed(b, a_text)[:HINT_MAX]
    if not ca and not cb:
        return ""
    lines = ["\nThese sentences appear in only one of the two documents. Write a row for each one that changes the",
             "meaning (a number, date, duty, condition, scope or fact); skip ones that only reword the same thing."]
    lines += [f"- only in A: {u.text[:300]}" for u in ca] + [f"- only in B: {u.text[:300]}" for u in cb]
    return "\n".join(lines)


def _run(a: list[dict], b: list[dict], a_name: str, b_name: str, topic: str | None,
         hints: str = "") -> tuple[list[dict], list[str], bool]:
    """One model call over A passages `a` and B passages `b`. Returns (rows, models, verified)."""
    k = len(a)
    passages = [{"chunk": c["chunk"], "page": c["page"]} for c in a + b]
    rng = lambda lo, hi: f"{lo}-{hi}" if hi > lo else str(lo)  # noqa: E731
    task = TASK.format(a_range=rng(1, k), b_range=rng(k + 1, len(passages)), a_name=a_name, b_name=b_name,
                       topic_line=f"\nCompare them on this topic only: {topic}." if topic else "") + hints
    res = generate(Comparison, task, passages, role="judge", temperature=0.0, max_tokens=3500)
    rows = []
    for r in res.data.rows:
        sides = {}
        ok = True
        for key, lo, hi, chs, doc in (("a", 1, k, a, "a"), ("b", k + 1, len(passages), b, "b")):
            side = getattr(r, key)
            if side is None:
                continue
            cites = sorted({c for c in side.cites if lo <= c <= hi})
            if not cites or not side.text.strip() or (res.verified and side.support not in ("yes", "partial")):
                ok = False
                break
            twin = getattr(r, "b" if key == "a" else "a")
            sides[key] = _side(side.text.strip(), side.support, [chs[c - lo] for c in cites], doc, twin.text if twin else "")
        kind = "differs" if "a" in sides and "b" in sides else "only_a" if "a" in sides else "only_b" if "b" in sides else None
        if ok and kind and r.topic.strip() and r.difference.strip():
            rows.append({"topic": r.topic.strip(), "kind": kind, "difference": r.difference.strip(),
                         "a": sides.get("a"), "b": sides.get("b")})
    return rows, res.models, res.verified


def _absent(rows: list[dict], a: list[dict], b: list[dict], va: np.ndarray, vb: np.ndarray,
            pieces: tuple[Pieces, Pieces] | None = None, names: tuple[str, str] = ("A", "B"),
            unchecked: list[dict] | None = None) -> list[dict]:
    """Check one-sided rows against the whole other document (see the module docstring)."""
    out: list[dict] = []
    near: list[tuple[dict, list[dict]]] = []
    one = [r for r in rows if r["kind"] != "differs"]
    claims = _embed([(r["a"] or r["b"])["text"] for r in one])
    for r, v in zip(one, claims):
        other, vecs, doc = (b, vb, "b") if r["kind"] == "only_a" else (a, va, "a")
        if not len(other):
            out.append(r)
            continue
        s = vecs @ v
        j = int(s.argmax())
        r["closest"] = {**_cite(other[j], doc), "text": " ".join(other[j]["chunk"].split())[:400], "similarity": round(float(s[j]), 3)}
        out.append(r)
        # A long passage holds several sections: rank by its best piece too, or the section that answers the claim
        # loses to the passage that is most alike overall.
        if pieces:
            s = np.maximum(s, (pieces[1] if doc == "b" else pieces[0]).passage_scores(v, len(other)))
        near.append((r, [other[int(k)] for k in np.argsort(-s)[:CLOSEST]]))
    try:
        gone, turned = _twice(lambda: _second_look(near, names), "second look")
    except StructuredError as e:
        # the models are busy: the older, narrower check (drop a row the closest passages support)
        logger.warning("compare: second look unavailable (%s); verifying one-sided rows instead", e)
        sims = {id(r): r["closest"]["similarity"] for r, _ in near}
        gone, turned = set().union(*(_covered(g) for g in _by_direction(near))) | {k for k, s in sims.items() if s >= SAME_AS}, {}
        if unchecked is not None:                   # only the narrower check: shown, and counted as not fully checked
            unchecked += [r for r, _ in near if id(r) not in gone]
    return ([r for r in rows if r["kind"] == "differs"] + [turned.get(id(r), r) for r in out if id(r) not in gone])


class Recheck(BaseModel):
    id: int = Field(description="the claim's number")
    verdict: Literal["same", "differs", "absent"] = Field(
        description="same: the other document says this too, in any words; differs: it covers the same point but with "
                    "a different number, date, duty, condition, scope or party; absent: its passages don't cover it")
    same_cites: list[int] = Field(default_factory=list, description="for same only: the passages that say it")
    other: Side | None = Field(default=None, description="for differs only: what the other document says, citing its passages")
    difference: str = Field(default="", description="for differs only: one plain sentence on what differs")


class Rechecks(BaseModel):
    items: list[Recheck] = Field(default_factory=list)


RECHECK = """Each numbered claim below was written about one document and said to be missing from the other. Check that
against the passages listed for the claim, which are from the other document.
- same: the other document makes this point too, in any wording or units ("48 hours" and "two days" are the same;
  so are "a fortnight" and "14 days"). Every number, date, duty and condition must agree. List the passages that
  say it in "same_cites".
- differs: the other document covers the same point but says something different about it (another number, date,
  amount, duty, condition, scope or party). Give its position in "other", citing ONLY that claim's passages, and the
  difference in one plain sentence. Call the documents by their names.
- absent: none of the claim's passages covers the point.
One item per claim.

Claims:
{claims}"""
SECOND_LOOK_BATCH = 6     # claims per call (each brings CLOSEST passages)


def _by_direction(near: list[tuple[dict, list[dict]]]) -> list[list[tuple[dict, list[dict]]]]:
    """The one-sided rows split by the document they say is missing the point: each group only ever brings passages
    of that one document."""
    return [g for g in ([x for x in near if x[0]["kind"] == "only_a"], [x for x in near if x[0]["kind"] == "only_b"]) if g]


def _second_look(near: list[tuple[dict, list[dict]]], names: tuple[str, str]) -> tuple[set[int], dict[int, dict]]:
    """For one-sided rows: does the other document say the same (drop the row), say something else about the same
    point (the row becomes a difference with both sides cited), or not cover it (the row stays)? Returns (ids of rows
    to drop, {id of a row: the difference row it becomes}). Raises StructuredError when no model could answer."""
    from services.structured import llm_verify_statements

    gone: set[int] = set()
    turned: dict[int, dict] = {}
    # One direction per call: a call holding "missing from B" and "missing from A" claims shows passages of both
    # documents, and a claim was then "found" in its own document's passages (14 Dec: three real points dropped).
    batches = [side[s:s + SECOND_LOOK_BATCH] for side in _by_direction(near) for s in range(0, len(side), SECOND_LOOK_BATCH)]
    for batch in batches:
        passages, lines, ranges = [], [], []
        for n, (r, chunks) in enumerate(batch, 1):
            mine, theirs = (names[0], names[1]) if r["kind"] == "only_a" else (names[1], names[0])
            lo = len(passages) + 1
            passages += [{"chunk": c["chunk"], "page": c["page"]} for c in chunks]
            ranges.append((lo, len(passages)))
            lines.append(f'{n}. "{mine}" says: {(r["a"] or r["b"])["text"]} | other document: "{theirs}", passages '
                         f"{lo}-{len(passages)}")
        res = generate(Rechecks, RECHECK.format(claims="\n".join(lines)), passages, role="judge", temperature=0.0,
                       max_tokens=3000)
        same: list[tuple[dict, list[int]]] = []
        for item in res.data.items:
            if not 1 <= item.id <= len(batch):
                continue
            (r, chunks), (lo, hi) = batch[item.id - 1], ranges[item.id - 1]
            if item.verdict == "same":
                # "says the same" hides a point, so it needs proof: the claim must pass the strict check against the
                # passages named (a quick "same" dropped real differences: 50,000 pounds against 25,000)
                cites = sorted({c for c in item.same_cites if lo <= c <= hi}) or list(range(lo, hi + 1))
                same.append((r, cites))
            elif item.verdict == "differs" and item.other and item.difference.strip():
                cites = sorted({c for c in item.other.cites if lo <= c <= hi})
                if not cites or not item.other.text.strip() or (res.verified and item.other.support not in ("yes", "partial")):
                    continue                        # not shown to be in the other document: the row stays as it was
                doc = "b" if r["kind"] == "only_a" else "a"
                side = _side(item.other.text.strip(), item.other.support, [chunks[c - lo] for c in cites], doc,
                             (r["a"] or r["b"])["text"])
                turned[id(r)] = {"topic": r["topic"], "kind": "differs", "difference": item.difference.strip(),
                                 "a": r["a"] or side, "b": r["b"] or side}
                logger.info("compare: a one-sided row is a difference after all: %s", r["topic"])
        labels = llm_verify_statements([((r["a"] or r["b"])["text"], c) for r, c in same], passages) if same else []
        for (r, _), label in zip(same, labels or [], strict=False):
            if label == "yes":
                gone.add(id(r))
                logger.info("compare: dropped a one-sided row the other document makes too: %s", r["topic"])
    return gone, turned


class Sameness(BaseModel):
    id: int = Field(description="the pair's number")
    same: bool = Field(description="true only if the two statements give the same facts in other words")


class Samenesses(BaseModel):
    items: list[Sameness] = Field(default_factory=list)


SAME_FACT = """Each numbered pair below is two statements, one from each of two documents, that were reported as
different. The passages are the statements themselves: pair n is passages {pattern}.
Answer same=true only when both give the same facts in other words or other units: every number, amount, date,
duration, duty, condition, limit and party agrees once converted (a day = 24 hours, a week = 7 days, a fortnight =
14 days; "within", "inside", "no later than" and "at most" set the same limit; "48 hours" = "two days"; "may refuse a
delivery over two hours late" = "can send back a load that turns up more than two hours behind time"). Answer same=false if
anything differs, if one adds a condition, limit, exception or detail the other lacks, or if you are unsure.
One item per pair."""
SAME_FACT_BATCH = 15


# Words that set a duty or a certainty: "will be used" against "may be used" is a real change, whatever a model thinks
# (14 Dec: the check called it the same fact and the change was lost).
_MODAL = re.compile(r"\b(must|shall|will|would|should|may|might|can|could|required|optional|mandatory|need(?:s|ed)? to|"
                    r"ha(?:s|ve) to|not|never|no longer|only)\b", re.I)


_MODAL_KIND = {"must": "duty", "shall": "duty", "required": "duty", "mandatory": "duty", "need to": "duty", "needs to": "duty",
               "needed to": "duty", "has to": "duty", "have to": "duty", "will": "certain", "would": "certain",
               "should": "advice", "may": "allowed", "might": "allowed", "can": "allowed", "could": "allowed",
               "optional": "allowed", "not": "no", "never": "no", "no longer": "no", "only": "only"}


def _modals(text: str) -> set[str]:
    """The kinds of duty or certainty a statement sets: "may" and "can" are one kind (allowed), "will" another."""
    return {_MODAL_KIND[" ".join(m.lower().split())] for m in _MODAL.findall(text)}


def _twice(call, what: str):
    """A check that keeps invented rows out gets the comparison's own patience: one more try a minute later (a busy
    minute passes). Raises StructuredError if the second try fails too."""
    try:
        return call()
    except StructuredError as e:
        logger.warning("compare: %s unavailable (%s); trying again in %d s", what, e, RETRY_WAIT)
        time.sleep(RETRY_WAIT)
        return call()


def _same_fact(rows: list[dict], unchecked: list[dict] | None = None) -> set[int]:
    """The difference rows (by id) whose two sides state the same facts in other words: no difference at all. A row is
    kept whenever the models can't answer: a doubtful difference shown beats a real one hidden. Rows whose sides use
    different duty or certainty words aren't asked about: that difference is real."""
    rows = [r for r in rows if r["kind"] == "differs" and r.get("a") and r.get("b")
            and _modals(r["a"]["text"]) == _modals(r["b"]["text"])]
    gone: set[int] = set()
    for s in range(0, len(rows), SAME_FACT_BATCH):
        batch = rows[s:s + SAME_FACT_BATCH]
        passages = [{"chunk": r[side]["text"], "page": 1} for r in batch for side in "ab"]
        try:
            res = _twice(lambda passages=passages: generate(  # type: ignore[misc]
                Samenesses, SAME_FACT.format(pattern="2n-1 (first document) and 2n (second)"), passages,
                role="judge", verify=False, temperature=0.0, max_tokens=2000), "same-fact check")
        except StructuredError as e:
            logger.warning("compare: same-fact check unavailable (%s); %d rows kept unchecked", e, len(batch))
            if unchecked is not None:
                unchecked += batch
            continue
        for item in res.data.items:
            if item.same and 1 <= item.id <= len(batch):
                gone.add(id(batch[item.id - 1]))
                logger.info("compare: dropped a row whose sides say the same thing: %s", batch[item.id - 1]["topic"])
    return gone


def _covered(near: list[tuple[dict, list[dict]]]) -> set[int]:
    """The one-sided rows (by id) whose point the other document makes too, in its own words: the verifier finds the
    row's text supported by that document's closest passages."""
    if not near:
        return set()
    from services.structured import llm_verify_statements

    passages, items = [], []
    for r, chunks in near:
        start = len(passages)
        passages += [{"chunk": c["chunk"], "page": c["page"]} for c in chunks]
        items.append(((r["a"] or r["b"])["text"], list(range(start + 1, len(passages) + 1))))
    labels = llm_verify_statements(items, passages) or []
    gone = {id(r) for (r, _), label in zip(near, labels, strict=False) if label == "yes"}
    if gone:
        logger.info("compare: dropped %d one-sided row(s) the other document supports", len(gone))
    return gone


def _grounded(rows: list[dict], a: list[dict], b: list[dict], a_text: str, b_text: str) -> tuple[list[dict], int, int]:
    """Drop rows the text itself contradicts. Returns (rows, dropped as no textual difference, dropped as rewording).

    - A row whose cited passages contain no sentence missing from the other document points at text both
      documents share word for word: there is no difference there (this also catches "only in A" claims about
      passages B has too).
    - For near-copies, a row whose only changed sentences are rewordings (no number, date, duty or scope moved) is
      put to the same review version compare uses; if every one is judged immaterial, the row goes.
    """
    from services import versions

    by_a, by_b = {c["chunk_id"]: c for c in a}, {c["chunk_id"]: c for c in b}
    kept, same, reworded = [], 0, 0
    review: list[tuple[dict, list[vd.Change]]] = []
    for r in rows:
        ca = _changed([by_a[c["chunk_id"]] for c in (r["a"] or {}).get("cites", []) if c["chunk_id"] in by_a], b_text)
        cb = _changed([by_b[c["chunk_id"]] for c in (r["b"] or {}).get("cites", []) if c["chunk_id"] in by_b], a_text)
        if (r["kind"] == "only_a" and not ca) or (r["kind"] == "only_b" and not cb) or (not ca and not cb):
            same += 1
            continue
        # A passage can hold other edits too: judge the sentences the row quotes, not every change around them.
        ca, cb = _quoted(ca, r["a"]), _quoted(cb, r["b"])
        if r["kind"] == "differs" and ca and cb and len(ca) == len(cb):
            changes = []
            for u in ca:
                w = max(cb, key=lambda x: vd.similarity(u, x))
                ch = vd.Change("changed", u, w, 0, category=vd.category(u.text, w.text))
                changes.append(ch)
            if all(ch.category in ("wording", "format") for ch in changes) and all(vd.similarity(c.old, c.new) >= vd.PAIR_MIN for c in changes):
                for ch in changes:
                    ch.material = False if ch.category == "format" else None
                review.append((r, changes))
                continue
        kept.append(r)
    todo = [ch for _, chs in review for ch in chs if ch.material is None]
    if todo:
        versions.review(todo)
    for r, chs in review:
        if all(ch.material is False for ch in chs):
            reworded += 1
            logger.info("compare: dropped a row about rewording only: %s", r["topic"])
        else:
            kept.append(r)
    return kept, same, reworded


NEAR_COPY = 0.6           # share of sentences found verbatim in the other document: "two versions of one text"
SENTENCE_ROWS_MAX = 60
SAME_ROW = 0.75           # share of words in common for two rows on the same passages to be one point


def _sentence_rows(a: list[dict], b: list[dict], a_text: str, b_text: str) -> tuple[list[dict], list[str]]:
    """Near-copies: rows straight from the sentences only one side has (paired by similarity), judged by the
    version-compare review. Each side cites the passage that contains its sentence word for word."""
    from services import versions

    ca, cb = _changed(a, b_text), _changed(b, a_text)
    home_a = {u.key: c for c in a for u in vd.units({c["page"]: c["chunk"]})}
    home_b = {u.key: c for c in b for u in vd.units({c["page"]: c["chunk"]})}
    changes, used = [], set()
    for u in ca:
        best = max((w for w in cb if w.key not in used), key=lambda w: vd.similarity(u, w), default=None)
        if best is not None and vd.similarity(u, best) >= vd.PAIR_MIN:
            used.add(best.key)
            changes.append(vd.Change("changed", u, best, 0))
        else:
            changes.append(vd.Change("removed", u, None, 0))
    changes += [vd.Change("added", None, w, 0) for w in cb if w.key not in used]
    changes = changes[:SENTENCE_ROWS_MAX]
    for c in changes:
        c.category = vd.category(c.old.text if c.old else None, c.new.text if c.new else None)
        c.material = False if c.category == "format" else True if c.category in vd.MATERIAL_CATEGORIES else None
        c.explanation = vd.describe(c)
    _, models = versions.review(changes)
    rows = []
    for c in changes:
        if c.material is False:
            continue
        side = lambda u, home, doc: {"text": u.text, "quoted": True, "support": "yes", "cites": [_cite(home[u.key], doc)]} if u else None  # noqa: E731
        unit = c.new or c.old
        words = unit.text.split()
        rows.append({"topic": (unit.section or " ".join(words[:6]) + ("…" if len(words) > 6 else ""))[:80],
                     "kind": {"changed": "differs", "removed": "only_a", "added": "only_b"}[c.type],
                     "difference": c.explanation, "a": side(c.old, home_a, "a"), "b": side(c.new, home_b, "b"),
                     **({"unreviewed": True} if c.material is None else {})})
    return rows, models


ALSO_SAME_ROW = 0.4      # words in common for two rows giving the very same figures to be one point


def _dedupe(rows: list[dict]) -> list[dict]:
    """The same point written twice: overlapping passages on each side, and nearly the same words, or the same figures
    in fairly similar words (a long file's passage can be compared in two parts, and each part reports it). One pair
    of passages can hold several differences, so the passages alone don't make a duplicate."""
    seen: list[tuple[str, list[set], set[str], set[str]]] = []
    out = []
    for r in rows:
        sides = [r.get("a") or {}, r.get("b") or {}]
        cites = [{c["chunk_id"] for c in s.get("cites", [])} for s in sides]
        said = " ".join(s.get("text", "") for s in sides).lower()
        words, figures = set(re.findall(r"\w+", said)), set(re.findall(r"\d+(?:[.,]\d+)?", said))

        def same(kind, cs, w, f):
            if kind != r["kind"] or any(bool(x) != bool(y) or (x and not x & y) for x, y in zip(cites, cs)):
                return False
            overlap = len(words & w) / max(1, len(words | w))
            return overlap >= SAME_ROW or (bool(figures) and figures == f and overlap >= ALSO_SAME_ROW)

        if any(same(*s) for s in seen):
            continue
        seen.append((r["kind"], cites, words, figures))
        out.append(r)
    return out


def compare(a_chunks: list[dict], b_chunks: list[dict], a_name: str, b_name: str, topic: str | None = None,
            report: jobs.Report | None = None, allow_near_copy: bool = True) -> dict:
    """Rows of differences between two documents' passages ({chunk, page, chunk_id} each)."""
    a_all, b_all = _spread(a_chunks, MAX_PASSAGES), _spread(b_chunks, MAX_PASSAGES)
    if report:
        report("Lining up the two documents", 10)
    va, vb = _embed([c["chunk"] for c in a_all]), _embed([c["chunk"] for c in b_all])
    a_text, b_text = _flat(" ".join(c["chunk"] for c in a_chunks)), _flat(" ".join(c["chunk"] for c in b_chunks))
    batches: list[tuple[list[dict], list[dict]]] = []
    halves: dict[int, list] = {}      # batch number -> its passage pairs, so a batch no model could answer can be split
    stats = {"passages_a": len(a_chunks), "passages_b": len(b_chunks),
             # beyond MAX_PASSAGES a document is read at even intervals: the rest is never looked at
             "passages_left_out": len(a_chunks) - len(a_all) + len(b_chunks) - len(b_all)}
    shared = min(_shared(a_all, b_text), _shared(b_all, a_text)) if a_all and b_all else 0.0
    stats["shared_sentences"] = round(shared, 3)
    if allow_near_copy and not topic and shared >= NEAR_COPY:
        if report:
            report("These read as two versions of one text: comparing sentence by sentence", 30)
        rows, models = _sentence_rows(a_all, b_all, a_text, b_text)
        rows.sort(key=lambda r: min(c["chunk_id"] for c in (r["a"] or r["b"])["cites"]))
        stats.update(mode="near_copy", rows=len(rows), verified=True)
        return {"rows": rows, "stats": stats, "models": models, "topic": None}
    stats["mode"] = "topics"
    pieces = None
    if topic:
        q = _embed([topic])[0]
        top_a = [a_all[i] for i in np.argsort(-(va @ q))[:TOPIC_K]] if len(a_all) else []
        top_b = [b_all[i] for i in np.argsort(-(vb @ q))[:TOPIC_K]] if len(b_all) else []
        batches.append((sorted(top_a, key=lambda c: c["chunk_id"]), sorted(top_b, key=lambda c: c["chunk_id"])))
    else:
        pieces = (Pieces(a_all), Pieces(b_all))
        found, alone_a, alone_b = pairs(a_all, b_all, va, vb, pieces, cap=None)
        # Free models can read only so much: a big file is compared on its MAX_PAIRS most alike pairs, and says so.
        stats["pairs_left_out"] = max(0, len(found) - MAX_PAIRS)
        found = _strongest(found, MAX_PAIRS)
        stats.update(pairs=len(found), only_a_candidates=len(alone_a), only_b_candidates=len(alone_b))
        if len(a_all) + len(b_all) <= TOGETHER and (found or alone_a or alone_b):
            # (a passage both documents share word for word is in none of these: nothing to compare)
            whole_a, whole_b = {i for i, _, _ in found} | set(alone_a), {j for _, j, _ in found} | set(alone_b)
            batches.append(([a_all[i] for i in sorted(whole_a)], [b_all[j] for j in sorted(whole_b)]))
            found, alone_a, alone_b = [], [], []
        def by_pairs(chunk: list) -> tuple[list[dict], list[dict]]:
            return ([a_all[i] for i in sorted({i for i, _, _ in chunk})], [b_all[j] for j in sorted({j for _, j, _ in chunk})])

        for part in _pack(found, a_all, b_all):
            halves[len(batches)] = part
            batches.append(by_pairs(part))
        if alone_a or alone_b:
            # with the closest passages of the other document, so "only here" isn't said of something it covers too
            sim = va @ vb.T if len(a_all) and len(b_all) else np.zeros((len(a_all), len(b_all)))
            near_a = {int(i) for j in alone_b for i in np.argsort(-sim[:, j])[:2]}
            near_b = {int(j) for i in alone_a for j in np.argsort(-sim[i])[:2]}
            batches.append(([a_all[i] for i in sorted({*alone_a, *near_a})], [b_all[j] for j in sorted({*alone_b, *near_b})]))
    rows, models, verified, failed, split = [], [], True, 0, 0
    n = 0
    while n < len(batches):
        pa, pb = batches[n]
        n += 1
        if not pa and not pb:
            continue
        if report:
            report(f"Comparing part {n} of {len(batches)}", 15 + 75 * (n - 1) / max(1, len(batches)))
        part = None
        for attempt in (1, 2) if failed < 2 else (2,):          # a busy minute passes; a busy day isn't waited out
            try:
                part = _run(pa, pb, a_name, b_name, topic, _hints(pa, pb, a_text, b_text))
                break
            except StructuredError as e:
                logger.warning("compare batch %d failed (attempt %d): %s", n, attempt, e)
            if attempt == 1:
                time.sleep(RETRY_WAIT)
        if part is None and len(halves.get(n - 1, [])) > 1:
            # A model that answers nothing for many pairs at once (its output budget spent) can answer half as many.
            chunk = halves.pop(n - 1)
            logger.warning("compare batch %d failed; splitting its %d pairs in two", n, len(chunk))
            batches += [by_pairs(chunk[: len(chunk) // 2]), by_pairs(chunk[len(chunk) // 2:])]   # split once only
            split += 1
            continue
        if part is None:
            failed += 1
            continue
        got, used, ok = part
        rows += got
        verified = verified and ok
        models += [m for m in used if m not in models]
    if failed and failed == len(batches) - split:           # never "no differences" when nothing could be compared
        raise jobs.UserFacingError("The free AI models are busy right now. Try again in a few minutes.")
    rows, same, reworded = _grounded(rows, a_all, b_all, a_text, b_text)
    if report:
        report("Checking each difference against both documents", 92)
    unchecked: list[dict] = []
    rows = _dedupe(_absent(rows, a_all, b_all, va, vb, pieces, (a_name, b_name), unchecked))
    restated = _same_fact(rows, unchecked)
    rows = [r for r in rows if id(r) not in restated]
    # rows a busy model couldn't double-check: shown (a doubtful difference beats a hidden one), and counted so the
    # page can say so
    stats["rows_unchecked"] = len({id(r) for r in unchecked} & {id(r) for r in rows})
    stats.update(dropped_same_text=same, dropped_rewording=reworded, dropped_same_fact=len(restated))
    rows.sort(key=lambda r: min([c["chunk_id"] for c in ((r["a"] or r["b"]) or {}).get("cites", [])] or [0]))
    stats.update(rows=len(rows), verified=verified, batches=len(batches) - split, batches_failed=failed)
    return {"rows": rows, "stats": stats, "models": models, "topic": topic}


# ── The artifact ─────────────────────────────────────────────────────────

VERSION = "9"           # 3: names without extensions. 4: no passage left out; "only here" checked against the other.
                        # 5: a batch no model answers is split once. 6: sections inside long passages paired; one-sided
                        # rows re-checked against the other document only; restated facts dropped. 7: quotes are the cited passages' own sentences.
                        # 8: the checks against invented rows retry once; rows left unchecked counted. 9: a quote keeps the facts that differ


def _check(params: dict) -> str | None:
    other, topic = params.get("with"), params.get("topic", "")
    if not isinstance(other, str) or not other or set(params) - {"with", "topic"}:
        return 'Say which document to compare with: {"with": "<document id>", "topic": "optional"}.'
    if not isinstance(topic, str) or len(topic) > 200:
        return "The topic must be text of at most 200 characters."
    return None


def build(a_id: str, params: dict, report: jobs.Report) -> jobs.BuildOutput:
    from config import INDEX_DIR
    from models.database import Document, SessionLocal
    from services.access import share_a_collection
    from services.brief import load_chunks
    from services.demo import DEMO_CLIENT

    b_id = params["with"]
    with SessionLocal() as db:
        a = db.query(Document).filter(Document.id == a_id).first()
        b = db.query(Document).filter(Document.id == b_id).first()
        # The result is stored on A, so B must be A's owner's own document, a shared sample, or in a collection with A
        # (2.3; then only people who can read both may open it: services/access.can_read_artifact).
        if a is None or b is None or b.id == a.id or not (
                b.client_id in (DEMO_CLIENT, a.client_id) or (a.client_id != DEMO_CLIENT and share_a_collection(db, a, b))):
            raise jobs.UserFacingError("Those two documents can't be compared.")
        if b.status != "indexed":
            raise jobs.UserFacingError("The other document is still being processed.")
        info = {d.id: {"id": d.id, "filename": d.filename, "file_type": d.file_type, "pages": d.page_count} for d in (a, b)}
    try:
        a_chunks, b_chunks = load_chunks(a_id, INDEX_DIR), load_chunks(b_id, INDEX_DIR)
    except FileNotFoundError as e:
        raise jobs.UserFacingError("One of the documents has no index to read.") from e
    name = lambda f: os.path.splitext(f)[0]  # noqa: E731  (the model repeats names verbatim: no ".pdf" in prose)
    out = compare(a_chunks, b_chunks, name(info[a_id]["filename"]), name(info[b_id]["filename"]),
                  (params.get("topic") or "").strip() or None, report)
    return jobs.BuildOutput(payload={"a": info[a_id], "b": info[b_id], **{k: v for k, v in out.items() if k != "models"}},
                            models=out["models"])


def _register() -> None:
    from services import artifacts, features

    features.register("compare", default=True)

    @artifacts.register("compare", version=VERSION, feature="compare", est_tokens=12000, check_params=_check)
    def build_compare(doc, params, report):
        return build(doc.id, params, report)


_register()
