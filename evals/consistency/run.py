"""
R3 check on a seeded test set: plant known contradictions and gaps into real passages and see what the finder
reports. PRD target: precision >= 80% (findings that are real problems).

    python -m evals.consistency.run            # deterministic checks + statement candidates (no LLM)
    python -m evals.consistency.run --confirm  # also the LLM confirmation step (uses quota)

Documents: whole training-corpus documents (never the benchmark), chunked like the app. We plant, in passages far
apart: a sentence repeated with a changed number, a negated twin of a sentence, a reference to a section the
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


_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _middle(text: str, want) -> str | None:
    """A whole sentence from the middle of a passage (not its first fragment: passages overlap)."""
    parts = _SPLIT.split(text)
    for s in parts[1:-1]:
        if want(s):
            return s
    return None


def _has_number(s: str) -> bool:
    """A sentence with a quantity (not just a label like "CSF 2.0" or "Table 3")."""
    from services.consistency import _numbers

    return 8 <= len(s.split()) <= 40 and bool(_numbers(s)) and s.endswith(".")


def _is_plain(s: str) -> bool:
    return 10 <= len(s.split()) <= 35 and bool(re.search(r"\b(is|are|was|were)\b", s)) and         not re.search(r"\bnot\b", s) and s.endswith(".")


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


def seeded(doc: str, rng: random.Random) -> tuple[list[dict], list[dict]]:
    chunks = document_chunks(doc)
    n = len(chunks)
    truth = []
    order = list(range(n))
    rng.shuffle(order)
    # 1) changed number: a sentence repeated in a far passage with its number changed
    for i in order:
        s = _middle(chunks[i]["chunk"], _has_number)
        if s:
            from services.consistency import _numbers

            num = _numbers(s)[0].rstrip("%")
            changed = s.replace(num, str(round(float(num) * 2 + 3, 1)).rstrip("0").rstrip("."), 1)
            j = (i + n // 2) % n
            chunks[j]["chunk"] = _insert(chunks[j]["chunk"], changed)
            truth.append({"kind": "statements", "chunks": {i, j}, "seed": "changed number"})
            break
    # 2) negated twin
    for i in order[::-1]:
        s = _middle(chunks[i]["chunk"], _is_plain)
        if s:
            neg = re.sub(r"\b(is|are|was|were)\b", lambda m: m.group(1) + " not", s, count=1)
            j = (i + n // 3) % n
            chunks[j]["chunk"] = _insert(chunks[j]["chunk"], neg)
            truth.append({"kind": "statements", "chunks": {i, j}, "seed": "negation"})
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


def main() -> None:
    import config  # noqa: F401  (loads .env)
    from services import consistency

    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true", help="run the LLM confirmation of statement candidates")
    args = ap.parse_args()
    if args.confirm:
        from evals import patient

        patient.install()                  # the judge waits out rate limits instead of skipping the step
    rng = random.Random(0)
    rows, tp, fp, fn, cand_hits, cand_total = [], 0, 0, 0, 0, 0
    for doc in DOCS:
        chunks, truth = seeded(doc, rng)
        found = consistency.number_findings(chunks) + consistency.gap_findings(chunks, [])
        cands = consistency.statement_candidates(consistency.sentences(chunks))
        stmt_truth = [t for t in truth if t["kind"] == "statements"]
        cand_total += len(stmt_truth)
        cand_hits += sum(any({c["a"]["chunk_id"], c["b"]["chunk_id"]} == t["chunks"] for c in cands) for t in stmt_truth)
        if args.confirm:
            confirmed = consistency.confirm(cands) or []
            found += confirmed
        matched = set()
        for f in found:
            ids = {c["chunk_id"] for c in f["cites"]}
            hit = next((n for n, t in enumerate(truth) if t["kind"] == f["kind"] and ids & t["chunks"] and
                        (t["kind"] != "statements" or ids == t["chunks"])), None)
            if hit is not None:
                matched.add(hit)
                tp += 1
            else:
                fp += 1
            rows.append({"doc": doc, "kind": f["kind"], "summary": f["summary"], "detail": f["detail"][:300],
                         "seeded": hit is not None})
        expected = [t for t in truth if args.confirm or t["kind"] != "statements"]
        fn += sum(1 for n, t in enumerate(truth) if t in expected and n not in matched)
    out = {"documents": len(DOCS), "confirm_step": args.confirm, "findings": tp + fp, "seeded_found": tp,
           "unseeded_findings": fp, "missed": fn,
           "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / max(tp + fn, 1), 4),
           "statement_candidate_recall": round(cand_hits / max(cand_total, 1), 4),
           "note": "Unseeded findings are listed for review: some may be real inconsistencies in the source.",
           "rows": rows}
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for r in rows:
        if not r["seeded"]:
            print("UNSEEDED", r["doc"], r["kind"], r["summary"], "|", r["detail"][:200])


if __name__ == "__main__":
    main()
