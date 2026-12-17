"""
2.1 step B3: does cross-document compare find the real differences and invent none? (docs/product/PLAN-2.1.md)

Seeded pairs on real text (evals/benchmark/corpus): document B is document A with known edits, then both are
chunked the way uploads are (1024/128) and compared by services/doc_compare.py with the real models.

  material seeds   a number, a date, a duty word, a meaning flip, a scope word, one sentence removed, one added
  wording seeds    meaning-preserving synonyms: reporting one of these is an invented difference

  recall           a material seed is found: a row cites the passage holding it (A for the old text, B for the
                   new) and its text mentions what changed                                    target >= 80%
  invented         rows that match no material seed (including rows about a wording seed)   target 0

    python -m evals.compare.run [--write]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "evals" / "benchmark" / "corpus"
DOCS = [("nist-csf-2.0.pdf", range(1, 13)), ("northwind-q3-2026.txt", None)]   # CSF: its first 12 pages
SEED = 11
MATERIAL = {"number": 2, "date": 1, "duty": 2, "flip": 2, "scope": 1}
WORDING = 4
ADDED = "Every supplier must report a security incident to the customer within 24 hours."
STOP = set("the a an and or of to in on for with by is are be as at that this it its from will may can not".split())


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9.,%$]*", text.lower()) if w not in STOP}


def _raw(text: str) -> set[str]:
    """All words, stopwords included: an edit like will -> may or adding "not" is all stopwords. A sentence's own
    full stop or comma is not part of its last word ("3.5." is 3.5)."""
    return {w.rstrip(".,") for w in re.findall(r"[a-z0-9][a-z0-9.,%$]*", text.lower())}


def _stem(w: str) -> str:
    """decreases, decreasing, decreased -> decreas: a row may name the change in another form of the word."""
    return re.sub(r"(ing|es|ed|s|e)$", "", w) if len(w) > 4 and w.isalpha() else w


def _says(signal: set[str], said: set[str]) -> bool:
    return bool(signal & said) or bool({_stem(w) for w in signal} & {_stem(w) for w in said})


def make_pair(pages: dict[int, str], rng: random.Random) -> tuple[dict, dict, list[dict]]:
    """(A pages, B pages, seeds): both rebuilt from the same units; B carries the edits."""
    from evals.versions.run import KINDS
    from services import version_diff as vd

    us = vd.units(pages)
    body = [i for i, u in enumerate(us) if u.text != u.section and len(u.text.split()) >= 10]
    rng.shuffle(body)
    a_t, b_t = [u.text for u in us], [u.text for u in us]
    seeds, used = [], set()

    def far(i: int) -> bool:          # one seed per neighbourhood, so a passage holds at most one
        return all(abs(i - j) > 3 for j in used)
    for kind, n in [*MATERIAL.items(), ("synonym", WORDING)]:
        edit = KINDS[kind][0]
        for i in body:
            if n == 0:
                break
            if i in used or (not far(i) and len(body) > 40):
                continue
            new = edit(us[i].text)
            if not new or new == us[i].text:
                continue
            used.add(i)
            b_t[i] = new
            seeds.append({"kind": kind, "material": kind != "synonym", "old": us[i].text, "new": new,
                          "signal": (_raw(new) - _raw(us[i].text)) or (_raw(us[i].text) - _raw(new))})
            n -= 1
    def free() -> int:
        return next((i for i in body if i not in used and far(i)), None) or next(i for i in body if i not in used)
    gone = free()
    used.add(gone)
    seeds.append({"kind": "removed", "material": True, "old": us[gone].text, "new": None, "signal": _words(us[gone].text)})
    b_t[gone] = None
    at = free()
    used.add(at)
    b_t[at] = b_t[at] + " " + ADDED
    seeds.append({"kind": "added", "material": True, "old": None, "new": ADDED, "signal": _words(ADDED)})

    def rebuild(texts):
        out: dict[int, list[str]] = {}
        for u, t in zip(us, texts):
            if t is not None:
                out.setdefault(u.page, []).append(t)
        return {p: "\n\n".join(ts) for p, ts in out.items()}
    return rebuild(a_t), rebuild(b_t), seeds


def chunk(pages: dict[int, str]) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    sp = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=128)
    out = []
    for p, t in sorted(pages.items()):
        out += [{"chunk": c, "page": p} for c in sp.split_text(t)]
    return [{**c, "chunk_id": i} for i, c in enumerate(out)]


def _norm(t: str) -> str:
    return re.sub(r"[^\w]+", "", t.lower())


def covers(row: dict, seed: dict, a: list[dict], b: list[dict]) -> bool:
    texts = {"a": a, "b": b}
    cited = {side: [_norm(texts[side][c["chunk_id"]]["chunk"]) for c in (row.get(side) or {}).get("cites", [])] for side in "ab"}
    # the old text is cited in A, or the new text in B (a sentence may straddle two passages: match its first half)
    hit = ((seed["old"] and any(_norm(seed["old"])[:80] in t for t in cited["a"]))
           or (seed["new"] and any(_norm(seed["new"])[:80] in t for t in cited["b"])))
    said = _raw(" ".join([(row.get("a") or {}).get("text", ""), (row.get("b") or {}).get("text", ""), row["difference"]]))
    return bool(hit) and _says(seed["signal"], said)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--model-only", action="store_true", help="force the model path (as for unrelated documents)")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / "documind-backend" / ".env")
    from services import doc_compare
    from services.ingestion import read_document

    rng = random.Random(SEED)
    all_seeds, all_rows, per_doc, models = [], [], {}, set()
    for name, keep in DOCS:
        path = CORPUS / name
        page_texts, _ = read_document(str(path), path.suffix.lstrip("."))
        pages = {p["page"]: p["text"] for p in page_texts if keep is None or p["page"] in keep}
        pa, pb, seeds = make_pair(pages, rng)
        a, b = chunk(pa), chunk(pb)
        out = doc_compare.compare(a, b, f"{name} (A)", f"{name} (B)", allow_near_copy=not args.model_only)
        models.update(out["models"])
        for s in seeds:
            s["doc"] = name
            s["found_by"] = [i for i, r in enumerate(out["rows"]) if covers(r, s, a, b)]
        invented = [r for r in out["rows"] if not any(covers(r, s, a, b) for s in seeds if s["material"])]
        for r in out["rows"]:
            r["doc"] = name
            r["invented"] = r in invented
        per_doc[name] = {"passages": [len(a), len(b)], "stats": out["stats"], "rows": len(out["rows"]), "invented": len(invented)}
        print(f"{name}: {len(a)}/{len(b)} passages, {out['stats']}, invented {len(invented)}")
        all_seeds += seeds
        all_rows += out["rows"]

    mat = [s for s in all_seeds if s["material"]]
    recall = sum(bool(s["found_by"]) for s in mat) / len(mat)
    wording_reported = sum(bool(s["found_by"]) for s in all_seeds if not s["material"])
    invented = sum(r["invented"] for r in all_rows)
    result = {"recall": round(recall, 3), "material_seeds": len(mat), "invented_rows": invented, "rows": len(all_rows),
              "wording_seeds": len(all_seeds) - len(mat), "wording_reported": wording_reported,
              "targets": {"recall": 0.8, "invented_rows": 0}, "models": sorted(models), "per_doc": per_doc,
              "seeds": [{**s, "signal": sorted(s["signal"])[:12]} for s in all_seeds], "row_list": all_rows}
    print(json.dumps({k: result[k] for k in ("recall", "material_seeds", "invented_rows", "rows", "wording_reported", "models")}, indent=1))
    for s in mat:
        if not s["found_by"]:
            print("MISSED", s["doc"], s["kind"], "|", (s["old"] or "")[:100], "->", (s["new"] or "")[:100])
    for r in all_rows:
        if r["invented"]:
            print("INVENTED", r["doc"], r["kind"], r["topic"], "|", r["difference"][:160])
    if args.write:
        (HERE / ("results-model-only.json" if args.model_only else "results.json")).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
