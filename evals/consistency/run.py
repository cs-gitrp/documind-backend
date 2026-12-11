"""
R3 check on a seeded test set: plant known contradictions and gaps into real passages and see what the finder
reports. PRD target: precision >= 80% (findings that are real problems).

    python -m evals.consistency.run            # deterministic checks + statement candidates (no LLM)
    python -m evals.consistency.run --confirm  # also the LLM confirmation step (uses quota)
    python -m evals.consistency.run --confirm --heldout   # documents the finder was never tuned on, more plants each

Documents: whole training-corpus documents (never the benchmark), chunked like the app. We plant, a few
pages apart: a fact restated with a changed number, a negated twin of a sentence, a reference to a section the
document doesn't have, a list that doesn't match its stated count, and shares that add up past 100%. The
untouched passages are the negatives: anything reported there is a false alarm unless it is a real
inconsistency in the source (reviewed by hand in results.json).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = ["NIST.SP.800-61r3.pdf", "p970.pdf", "financial-stability-report-20241122.pdf", "10050-medicare-and-you.pdf"]
# Never looked at while tuning; p501 is written in worked examples like p970, where every false alarm was.
HELDOUT = ["p501.pdf", "NIST.CSWP.01162020.pdf", "CDOC-110hdoc50.pdf", "are-you-ready-guide.pdf",
           "nasa-20170011268.pdf", "nasa-20230014877.pdf"]


_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _middle(text: str, want) -> str | None:
    """A whole sentence from the middle of a passage (not its first fragment: passages overlap)."""
    parts = _SPLIT.split(text)
    for s in parts[1:-1]:
        if want(s):
            return s
    return None


# "below 2" and "below 7" can both be true: a changed limit isn't a contradiction, so it can't be a planted one.
_LIMIT = re.compile(r"\b(above|below|over|under|more|less|fewer|greater|higher|lower|least|most|up to|exceeds?|about|"
                    r"approximately|around|nearly|almost|minimum|maximum|limit)\b", re.I)


# Text a person wouldn't read as a statement of fact: contents lines, chart labels, references, phone numbers.
_NOT_PROSE = re.compile(r"\.{4,}|^\s*[\d.]+\s*$|\[\w|\d-\d|\(\d{4}\)|\bvol\b|https?:|\bISBN\b|-\s*$", re.I | re.M)


def _is_prose(s: str) -> bool:
    words = s.split()
    return "As stated elsewhere" not in s and not _NOT_PROSE.search(s) and sum(bool(re.fullmatch(r"[a-z]+[,;:]?", w)) for w in words) >= 0.5 * len(words)


def _has_number(s: str) -> bool:
    """A sentence with an exact quantity (not just a label like "CSF 2.0" or "Table 3")."""
    from services.consistency import _numbers

    return _is_prose(s) and not _LIMIT.search(s) and not re.search(r"\d(?:st|nd|rd|th)\b", s) and 8 <= len(s.split()) <= 40 and bool(_numbers(s)) and s.endswith(".")


def _change_number(s: str) -> str | None:
    """The sentence with its first quantity changed by a believable amount, written the way it was."""
    from services.consistency import _numbers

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


def _restated(s: str) -> str:
    """How a document contradicts itself: it repeats a fact, wrongly. Without the lead-in the same words in another
    paragraph are often about something else there, and "not a contradiction" is a fair verdict."""
    return f"As stated elsewhere in this document: {s}"


def _is_plain(s: str) -> bool:
    return _is_prose(s) and 10 <= len(s.split()) <= 35 and bool(re.search(r"\b(is|are|was|were)\b", s)) and         not re.search(r"\bnot\b", s) and s.endswith(".")


def _insert(text: str, sentence: str) -> str:
    """Put a planted sentence between two whole sentences in the middle of a passage (passages are cut at a
    fixed size, so appending at the end would merge it into an unfinished fragment)."""
    parts = _SPLIT.split(text)
    k = max(1, len(parts) // 2)
    return " ".join(parts[:k] + [sentence] + parts[k:])


def document_chunks(doc: str) -> list[dict]:
    """The whole document, chunked exactly like the app (so references and headings are all there)."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from training.corpus import _pages

    splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
    out = []
    for page_no, page in enumerate(_pages(doc), 1):
        for c in splitter.split_text(page):
            out.append({"chunk": c, "page": page_no, "chunk_id": len(out)})
    return out


def seeded(doc: str, rng: random.Random, each: int = 5) -> tuple[list[dict], list[dict]]:
    """The document's passages with planted problems, and what was planted (`each`: changed numbers, and negations)."""
    chunks = document_chunks(doc)
    n = len(chunks)
    truth = []
    order = list(range(n))
    rng.shuffle(order)
    # 1) changed number: a sentence repeated in a far passage with its number changed
    for i in order:
        s = _middle(chunks[i]["chunk"], _has_number)
        if s:
            changed = _change_number(s)
            if not changed:
                continue
            changed = _restated(changed)
            j = (i + 8) % n                                      # a few pages on: the same subject, another passage
            chunks[j]["chunk"] = _insert(chunks[j]["chunk"], changed)
            truth.append({"kind": "statements", "chunks": {i, j}, "seed": "changed number", "a": s, "b": changed})
            if sum(t["seed"] == "changed number" for t in truth) == each:
                break
    # 2) negated twin
    for i in order[::-1]:
        s = _middle(chunks[i]["chunk"], _is_plain)
        if s:
            neg = re.sub(r"\b(is|are|was|were)\b", lambda m: m.group(1) + " not", s, count=1)
            neg = _restated(neg)
            j = (i + 8) % n
            chunks[j]["chunk"] = _insert(chunks[j]["chunk"], neg)
            truth.append({"kind": "statements", "chunks": {i, j}, "seed": "negation", "a": s, "b": neg})
            if sum(t["seed"] == "negation" for t in truth) == each:
                break
    # 3) a reference to a section the document doesn't have
    k = rng.randrange(n)
    chunks[k]["chunk"] = _insert(chunks[k]["chunk"], "The full procedure is described in Appendix Q.")
    truth.append({"kind": "gap", "chunks": {k}, "seed": "missing appendix"})
    # 4) a stated count its list contradicts
    k2 = rng.randrange(n)
    chunks[k2]["chunk"] = _insert(chunks[k2]["chunk"], "Three issues were identified during the review. First, staffing was "
                                  "short. Second, tooling was outdated. Third, reporting was slow. Fourth, budgets were unclear.")
    truth.append({"kind": "numbers", "chunks": {k2}, "seed": "count"})
    # 5) shares of one whole past 100%
    k3 = rng.randrange(n)
    chunks[k3]["chunk"] = _insert(chunks[k3]["chunk"], "Of total spending, 62% went to operations and 51% went to capital projects.")
    truth.append({"kind": "numbers", "chunks": {k3}, "seed": "shares"})
    return chunks, truth


def _is_this_plant(finding: dict, plant: dict) -> bool:
    """The planted sentence is one side of the finding. The other needn't be the sentence it was made from: a document
    often states the same fact more than once, and the plant contradicts each of them."""
    def flat(s: str) -> str:
        return " ".join(s.split())
    return flat(plant["b"]).split(": ", 1)[-1][:80] in flat(finding["detail"])


def main() -> None:
    import config  # noqa: F401  (loads .env)
    from services import consistency

    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="run the LLM confirmation of statement candidates")
    ap.add_argument("--heldout", action="store_true", help="the documents the finder was never tuned on")
    args = ap.parse_args()
    if args.confirm:
        from evals import patient

        patient.install()                  # the judge waits out rate limits instead of skipping the step
    rng = random.Random(0)
    rows, missed, tp, fp, fn, cand_hits, cand_total, unchecked = [], [], 0, 0, 0, 0, 0, 0
    stmt_planted = stmt_found = 0
    docs = HELDOUT if args.heldout else DOCS
    for doc in docs:
        chunks, truth = seeded(doc, rng, each=5)
        found = consistency.number_findings(chunks) + consistency.gap_findings(chunks, [])
        cands = consistency.statement_candidates(consistency.sentences(chunks))
        stmt_truth = [t for t in truth if t["kind"] == "statements"]
        cand_total += len(stmt_truth)
        cand_hits += sum(any({c["a"]["chunk_id"], c["b"]["chunk_id"]} == t["chunks"] for c in cands) for t in stmt_truth)
        if args.confirm:
            confirmed, skipped = consistency.confirm(cands)
            unchecked += skipped
            found += confirmed
        matched = set()
        for f in found:
            ids = {c["chunk_id"] for c in f["cites"]}
            hit = next((n for n, t in enumerate(truth) if t["kind"] == f["kind"] and ids & t["chunks"] and
                        (t["kind"] != "statements" or _is_this_plant(f, t))), None)
            if hit is not None:
                tp += hit not in matched
                matched.add(hit)
            else:
                fp += 1
            rows.append({"doc": doc, "kind": f["kind"], "summary": f["summary"], "detail": f["detail"][:700],
                         "seeded": hit is not None})
        expected = [t for t in truth if args.confirm or t["kind"] != "statements"]
        fn += sum(1 for n, t in enumerate(truth) if t in expected and n not in matched)
        stmt_planted += len(stmt_truth)
        stmt_found += sum(truth[n]["kind"] == "statements" for n in matched)
        missed += [{"doc": doc, "seed": t["seed"], "a": t.get("a", ""), "b": t.get("b", ""),
                    "reached_the_model": any({c["a"]["chunk_id"], c["b"]["chunk_id"]} == t["chunks"] for c in cands)}
                   for n, t in enumerate(truth) if t in expected and n not in matched]
        print(f"{doc}: {len(cands)} pairs, {len(matched)}/{len(expected)} planted found, "
              f"{sum(not r['seeded'] for r in rows if r['doc'] == doc)} unplanted findings", flush=True)
    out = {"documents": len(docs), "confirm_step": args.confirm, "findings": tp + fp, "seeded_found": tp,
           "unseeded_findings": fp, "missed": fn, "unchecked_pairs": unchecked,
           "statements": {"planted": stmt_planted, "found": stmt_found},
           "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4),
           "statement_candidate_recall": round(cand_hits / max(cand_total, 1), 4),
           "note": "Unseeded findings are listed for review: some may be real inconsistencies in the source.",
           "missed_rows": missed, "rows": rows}
    (HERE / ("results-heldout.json" if args.heldout else "results.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "missed_rows")}, indent=1))
    for m in missed:
        print("MISSED", m)
    for r in rows:
        if not r["seeded"]:
            print("UNSEEDED", r["doc"], r["kind"], r["summary"], "|", r["detail"][:200])


if __name__ == "__main__":
    main()
