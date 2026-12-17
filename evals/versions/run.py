"""
2.1 step C3: does version compare find the changes that matter, and leave rewording alone? (docs/product/PLAN-2.1.md)

Seeded edits on real text (the benchmark corpus, evals/benchmark/corpus): a "v2" of each document is made by editing
known sentences, then the full pipeline runs (services/version_diff.py + the model's review in services/versions.py).

  material seeds   numbers, dates, duty words (must -> may, negation), scope words (all -> some), meaning flips
                   (increase -> decrease: no keyword gives these away, the model must catch them), and a sentence
                   added and one removed
  wording seeds    meaning-preserving synonyms (use -> utilize), typo fixes, punctuation

  material recall  a material seed is found AND marked material                     target >= 90%
  wording safety   no wording seed is marked material                               target 0
  coverage         every seed shows up as a change at all
Also reported: changes outside the seeds (should be 0: unchanged text never shows as a change).

    python -m evals.versions.run [--write]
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
DOCS = ["nist-csf-2.0.pdf", "northwind-q3-2026.txt"]
SEED = 7
PER_KIND = 2

SYNONYMS = [("use", "utilize"), ("help", "assist"), ("helps", "assists"), ("show", "demonstrate"), ("shows", "demonstrates"),
            ("begin", "start"), ("also", "additionally"), ("many", "numerous"), ("enough", "sufficient"),
            ("get", "obtain"), ("buy", "purchase"), ("main", "primary"), ("big", "large"), ("clear", "evident"),
            ("goal", "aim"), ("goals", "aims"), ("ways", "methods"), ("examples", "instances"), ("improve", "enhance"),
            ("understand", "comprehend"), ("important", "essential"), ("quickly", "rapidly"), ("often", "frequently")]
FLIPS = [("increase", "decrease"), ("increased", "decreased"), ("higher", "lower"), ("before", "after"),
         ("internal", "external"), ("grew", "shrank"), ("gain", "loss"), ("strengths", "weaknesses"), ("up", "down"),
         ("improved", "worsened"), ("positive", "negative"), ("first", "last"), ("largest", "smallest")]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
ADDED = ["Every supplier must report a security incident to the customer within 24 hours.",
         "The finance team now manages the program."]


def _word_swap(text: str, pairs: list[tuple[str, str]]) -> str | None:
    for a, b in pairs:
        m = re.search(rf"\b{a}\b", text)
        if m:
            return text[:m.start()] + b + text[m.end():]
    return None


def _number(text: str) -> str | None:
    m = next((m for m in re.finditer(r"(?<![\w.])\d[\d,]*(\.\d+)?", text) if not re.fullmatch(r"(19|20)\d\d", m.group(0))), None)
    if not m:
        return None
    raw = m.group(0).replace(",", "")
    new = str(round(float(raw) * 1.25 + 1, 1 if "." in raw else None))
    return text[:m.start()] + new + text[m.end():]


def _date(text: str) -> str | None:
    for i, mo in enumerate(MONTHS):
        if re.search(rf"\b{mo}\b", text):
            return re.sub(rf"\b{mo}\b", MONTHS[(i + 2) % 12], text, count=1)
    m = re.search(r"\b(19|20)\d\d\b", text)
    return text[:m.start()] + str(int(m.group(0)) + 1) + text[m.end():] if m else None


def _duty(text: str) -> str | None:
    for a, b in (("should", "may"), ("must", "may"), ("shall", "may"), ("will", "may")):
        if re.search(rf"\b{a}\b", text):
            return re.sub(rf"\b{a}\b", b, text, count=1)
    m = re.search(r"\b(is|are|can)\b", text)
    return text[:m.end()] + " not" + text[m.end():] if m else None


def _scope(text: str) -> str | None:
    for a, b in (("all", "some"), ("All", "Some"), ("every", "one"), ("any", "certain"), ("only", "mainly")):
        if re.search(rf"\b{a}\b", text):
            return re.sub(rf"\b{a}\b", b, text, count=1)
    return None


def _typo(text: str) -> str | None:
    """The OLD side gets the typo (two letters swapped in a long word); the new version fixes it."""
    m = next((m for m in re.finditer(r"\b[a-z]{7,}\b", text)), None)
    if not m:
        return None
    w = m.group(0)
    return text[:m.start()] + w[:3] + w[4] + w[3] + w[5:] + text[m.end():]


def _punct(text: str) -> str | None:
    m = re.search(r"\b(and|but)\b", text)
    return text[:m.start()].rstrip() + ", " + text[m.start():] if m and text[m.start() - 2] != "," else None


KINDS = {  # kind -> (edit, expected material, edit applies to the old side instead of the new)
    "number": (_number, True, False), "date": (_date, True, False), "duty": (_duty, True, False),
    "scope": (_scope, True, False), "flip": (lambda t: _word_swap(t, FLIPS), True, False),
    "synonym": (lambda t: _word_swap(t, SYNONYMS), False, False), "typo": (_typo, False, True),
    "punctuation": (_punct, False, False),
}
COUNTS = {"number": PER_KIND, "date": PER_KIND, "duty": PER_KIND, "scope": PER_KIND, "flip": PER_KIND,
          "synonym": 4 * PER_KIND, "typo": PER_KIND, "punctuation": PER_KIND}


def make_versions(pages: dict[int, str], rng: random.Random) -> tuple[dict, dict, list[dict]]:
    """(old pages, new pages, seeds): both versions rebuilt from the same units, with the seeded edits applied."""
    from services import version_diff as vd

    us = vd.units(pages)
    body = [i for i, u in enumerate(us) if u.text != u.section and len(u.text.split()) >= 8]
    rng.shuffle(body)
    old_t, new_t = [u.text for u in us], [u.text for u in us]
    seeds, used = [], set()
    for kind, n in COUNTS.items():
        edit, material, on_old = KINDS[kind]
        for i in body:
            if n == 0:
                break
            if i in used:
                continue
            changed = edit(us[i].text)
            if not changed or changed == us[i].text:
                continue
            used.add(i)
            if on_old:
                old_t[i] = changed
            else:
                new_t[i] = changed
            seeds.append({"kind": kind, "material": material, "old": old_t[i], "new": new_t[i], "page": us[i].page})
            n -= 1
    removed = next(i for i in body if i not in used)
    used.add(removed)
    seeds.append({"kind": "removed", "material": True, "old": old_t[removed], "new": None, "page": us[removed].page})
    new_t[removed] = None
    for k, sent in enumerate(ADDED):
        at = next(i for i in body if i not in used)
        used.add(at)
        new_t[at] = new_t[at] + "\n\n" + sent
        seeds.append({"kind": "added", "material": True, "old": None, "new": sent, "page": us[at].page})

    def rebuild(texts):
        out: dict[int, list[str]] = {}
        for u, t in zip(us, texts):
            if t is not None:
                out.setdefault(u.page, []).append(t)
        return {p: "\n\n".join(ts) for p, ts in out.items()}
    return rebuild(old_t), rebuild(new_t), seeds


def match(seed: dict, changes: list) -> object | None:
    for c in changes:
        o, n = (c.old.text if c.old else None), (c.new.text if c.new else None)
        if seed["old"] is not None and o == seed["old"] and (seed["new"] is None or n == seed["new"]):
            return c
        if seed["old"] is None and n == seed["new"]:
            return c
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / "documind-backend" / ".env")     # worktrees keep their keys in the main checkout
    from services import version_diff as vd
    from services import versions
    from services.ingestion import read_document

    rng = random.Random(SEED)
    rows, models, per_doc = [], set(), {}
    for name in DOCS:
        path = CORPUS / name
        page_texts, _ = read_document(str(path), path.suffix.lstrip("."))
        old, new, seeds = make_versions({p["page"]: p["text"] for p in page_texts}, rng)
        changes = vd.diff(old, new)
        for c in changes:
            c.explanation = vd.describe(c)
        reviewed, used = versions.review(changes)
        models.update(used)
        matched = set()
        for s in seeds:
            c = match(s, changes)
            if c is not None:
                matched.add(id(c))
            rows.append({**s, "doc": name, "found": c is not None, "type": c.type if c else None,
                         "category": c.category if c else None, "marked_material": c.material if c else None,
                         "explanation": c.explanation if c else None})
        extra = [c for c in changes if id(c) not in matched]
        per_doc[name] = {"changes": len(changes), "reviewed": reviewed, "outside_seeds": len(extra),
                         "outside_examples": [{"type": c.type, "old": c.old.text[:120] if c.old else None,
                                               "new": c.new.text[:120] if c.new else None} for c in extra[:5]]}
        print(f"{name}: {len(seeds)} seeds, {len(changes)} changes, reviewed {reviewed}, outside seeds {len(extra)}")

    mat = [r for r in rows if r["material"]]
    word = [r for r in rows if not r["material"]]
    recall = sum(r["found"] and r["marked_material"] is True for r in mat) / len(mat)
    false_material = [r for r in word if r["marked_material"] is True]
    coverage = sum(r["found"] for r in rows) / len(rows)
    by_kind = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"n": 0, "found": 0, "material": 0, "minor": 0, "unjudged": 0})
        k["n"] += 1
        k["found"] += r["found"]
        k["material" if r["marked_material"] is True else "minor" if r["marked_material"] is False else "unjudged"] += r["found"]
    result = {
        "material_recall": round(recall, 3), "material_seeds": len(mat),
        "wording_called_material": len(false_material), "wording_seeds": len(word),
        "coverage": round(coverage, 3), "by_kind": by_kind, "per_doc": per_doc, "models": sorted(models),
        "seeds": rows,
        "targets": {"material_recall": 0.9, "wording_called_material": 0},
        "misses": [r for r in rows if (r["material"] and r["marked_material"] is not True) or (not r["material"] and r["marked_material"] is True)],
    }
    print(json.dumps({k: v for k, v in result.items() if k not in ("misses", "per_doc", "seeds", "by_kind")}, indent=1))
    for r in result["misses"]:
        print("MISS", r["kind"], r["category"], r["marked_material"], "|", (r["old"] or "")[:90], "->", (r["new"] or "")[:90], "|", r["explanation"])
    if args.write:
        (HERE / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
