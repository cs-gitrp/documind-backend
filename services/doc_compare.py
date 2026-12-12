"""
2.1 cross-document compare (PLAN-2.1 B1): how two documents differ, each side cited in its own document.

    rows = compare(a_chunks, b_chunks, "Policy 2025.pdf", "Policy 2026.pdf")

1. Pair passages. Both documents' passages are embedded with the same model (whatever their indexes use) and
   each passage is matched to its closest passage in the other document. A pair whose sentences all appear on
   the other side (allowing for shifted chunk boundaries) says the same thing and is skipped; a passage with no
   close match is a candidate "only in A / only in B". With a topic, the passages closest to the topic are used.
2. Compare. The kept pairs go to the model in small batches through services/structured.py: rows of topic,
   what A says, what B says, and the difference. Passages 1..k are A's, k+1..n are B's.
3. Check. A side may only cite its own document's passages; a side left without valid cites, or judged
   unsupported by the verifier, takes its row with it. A "B doesn't cover this" row is dropped when B has a
   passage that says the same as A's side (the model just wasn't shown it); otherwise the closest B passage is
   attached, so the reader can see what was checked.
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
BATCH = 8                 # pairs per model call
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


def pairs(a: list[dict], b: list[dict], va: np.ndarray, vb: np.ndarray) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """(differing pairs (ia, ib, similarity), A-only indexes, B-only indexes)."""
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
    out.sort(key=lambda p: -p[2])
    out = sorted(out[:MAX_PAIRS], key=lambda p: (p[0], p[1]))
    return out, alone_a, alone_b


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
            sides[key] = {"text": side.text.strip(), "support": side.support,
                          "cites": [_cite(chs[c - lo], doc) for c in cites]}
        kind = "differs" if "a" in sides and "b" in sides else "only_a" if "a" in sides else "only_b" if "b" in sides else None
        if ok and kind and r.topic.strip() and r.difference.strip():
            rows.append({"topic": r.topic.strip(), "kind": kind, "difference": r.difference.strip(),
                         "a": sides.get("a"), "b": sides.get("b")})
    return rows, res.models, res.verified


def _absent(rows: list[dict], a: list[dict], b: list[dict], va: np.ndarray, vb: np.ndarray) -> list[dict]:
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
        if float(s[j]) >= SAME_AS:
            logger.info("compare: dropped a one-sided row; the other document covers it (%.2f)", float(s[j]))
            continue
        r["closest"] = {**_cite(other[j], doc), "text": " ".join(other[j]["chunk"].split())[:400], "similarity": round(float(s[j]), 3)}
        out.append(r)
        near.append((r, [other[int(k)] for k in np.argsort(-s)[:CLOSEST]]))
    covered = _covered(near)
    return [r for r in rows if r["kind"] == "differs"] + [r for r in out if id(r) not in covered]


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
        side = lambda u, home, doc: {"text": u.text, "support": "yes", "cites": [_cite(home[u.key], doc)]} if u else None  # noqa: E731
        unit = c.new or c.old
        words = unit.text.split()
        rows.append({"topic": (unit.section or " ".join(words[:6]) + ("…" if len(words) > 6 else ""))[:80],
                     "kind": {"changed": "differs", "removed": "only_a", "added": "only_b"}[c.type],
                     "difference": c.explanation, "a": side(c.old, home_a, "a"), "b": side(c.new, home_b, "b"),
                     **({"unreviewed": True} if c.material is None else {})})
    return rows, models


def _dedupe(rows: list[dict]) -> list[dict]:
    """The same point written twice: the same passages and nearly the same words. (One pair of passages can hold several
    differences, so the passages alone don't make a duplicate.)"""
    seen: list[tuple[tuple, set[str]]] = []
    out = []
    for r in rows:
        sides = [r.get("a") or {}, r.get("b") or {}]
        key = (r["kind"], *(tuple(c["chunk_id"] for c in s.get("cites", [])) for s in sides))
        words = set(re.findall(r"\w+", " ".join(s.get("text", "") for s in sides).lower()))
        if any(k == key and len(words & w) >= SAME_ROW * len(words | w) for k, w in seen):
            continue
        seen.append((key, words))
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
    stats = {"passages_a": len(a_chunks), "passages_b": len(b_chunks)}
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
    if topic:
        q = _embed([topic])[0]
        top_a = [a_all[i] for i in np.argsort(-(va @ q))[:TOPIC_K]] if len(a_all) else []
        top_b = [b_all[i] for i in np.argsort(-(vb @ q))[:TOPIC_K]] if len(b_all) else []
        batches.append((sorted(top_a, key=lambda c: c["chunk_id"]), sorted(top_b, key=lambda c: c["chunk_id"])))
    else:
        found, alone_a, alone_b = pairs(a_all, b_all, va, vb)
        stats.update(pairs=len(found), only_a_candidates=len(alone_a), only_b_candidates=len(alone_b))
        if len(a_all) + len(b_all) <= TOGETHER and (found or alone_a or alone_b):
            # (a passage both documents share word for word is in none of these: nothing to compare)
            whole_a, whole_b = {i for i, _, _ in found} | set(alone_a), {j for _, j, _ in found} | set(alone_b)
            batches.append(([a_all[i] for i in sorted(whole_a)], [b_all[j] for j in sorted(whole_b)]))
            found, alone_a, alone_b = [], [], []
        def by_pairs(chunk: list) -> tuple[list[dict], list[dict]]:
            return ([a_all[i] for i in sorted({i for i, _, _ in chunk})], [b_all[j] for j in sorted({j for _, j, _ in chunk})])

        for s in range(0, len(found), BATCH):
            halves[len(batches)] = found[s:s + BATCH]
            batches.append(by_pairs(found[s:s + BATCH]))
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
    rows = _dedupe(_absent(rows, a_all, b_all, va, vb))
    stats.update(dropped_same_text=same, dropped_rewording=reworded)
    rows.sort(key=lambda r: min([c["chunk_id"] for c in ((r["a"] or r["b"]) or {}).get("cites", [])] or [0]))
    stats.update(rows=len(rows), verified=verified, batches=len(batches) - split, batches_failed=failed)
    return {"rows": rows, "stats": stats, "models": models, "topic": topic}


# ── The artifact ─────────────────────────────────────────────────────────

VERSION = "5"           # 3: names without extensions. 4: no passage left out; "only here" checked against the other. 5: a batch no model answers is split once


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
    from services.brief import load_chunks
    from services.demo import DEMO_CLIENT

    b_id = params["with"]
    with SessionLocal() as db:
        a = db.query(Document).filter(Document.id == a_id).first()
        b = db.query(Document).filter(Document.id == b_id).first()
        # The result is stored on A, so B must be A's owner's own document or a shared sample.
        if a is None or b is None or b.id == a.id or not (b.client_id == DEMO_CLIENT or b.client_id == a.client_id):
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
