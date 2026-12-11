"""
D1 check: extract actions from hand-written fixture documents and score them against a gold list.

    python -m evals.actions.run            # recall, date handling, unmatched items listed for review
    python -m evals.actions.run --judge    # also precision: every item judged against its cited passage

Fixtures are the fictional documents in evals/templates/fixtures (a lease, meeting minutes, a policy, a licence
notice with exact dates). Gold items are matched by the strings they must contain; extra items aren't wrong by
default (a document has more obligations than any gold list), so precision comes from the independent judge.
Date handling: an exact date must normalise to the gold ISO date; relative and year-less dates must never
become a date. Writes evals/actions/results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURES = ROOT / "evals" / "templates" / "fixtures"
INDEX = ROOT / "evals" / "templates" / ".index"
os.environ["INDEX_DIR"] = str(INDEX)                  # before config is imported
sys.path.insert(0, str(ROOT))


def _norm(s: str) -> str:
    # models write "90\u2011day" with a non-breaking hyphen and "\u2019" for an apostrophe: the same words
    return " ".join(re.sub("[\u2010-\u2015\u2212]", "-", s.lower().replace("\u2019", "'")).split())


def main() -> None:
    import config  # noqa: F401  (loads .env; INDEX_DIR above wins)
    from services import actions, jobs
    from services.ingestion import run_ingestion

    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    gold = json.loads((HERE / "gold.json").read_text(encoding="utf-8"))["docs"]
    INDEX.mkdir(exist_ok=True)
    rows, found, total, date_ok, date_n, invented_dates, labels = [], 0, 0, 0, 0, 0, {}
    models: set[str] = set()
    for doc, want in gold.items():
        doc_id = Path(doc).stem
        if not (INDEX / f"{doc_id}_meta.json").exists():
            run_ingestion(str(FIXTURES / doc), "txt", doc_id, 1024, 128)
        try:
            built = actions.build(doc_id, lambda *a, **k: None)
        except jobs.UserFacingError as e:
            # Every model is out of quota: stop without writing a misleading result (rerun later).
            print(f"stopping at {doc}: {e}", flush=True)
            return
        items = built.payload["items"]
        models.update(built.models)
        meta = json.loads((INDEX / f"{doc_id}_meta.json").read_text(encoding="utf-8"))
        used: set[int] = set()
        for g in want:
            total += 1
            hit = next((i for i, it in enumerate(items) if i not in used and
                        all(_norm(m) in _norm(f"{it['who']} {it['text']} {it['due']}") for m in g["must"])), None)
            row = {"doc": doc, "gold": g["must"], "found": hit is not None}
            if hit is not None:
                used.add(hit)
                found += 1
                it = items[hit]
                row.update(item=it["text"], due=it["due"], date=it["date"], date_status=it["date_status"])
                if "status" in g:
                    date_n += 1
                    ok = it["date_status"] == g["status"] and it["date"] == g.get("date")
                    date_ok += ok
                    row["date_ok"] = ok
            rows.append(row)
        for i, it in enumerate(items):
            if it["date"] and not any(g.get("date") == it["date"] for g in want):
                invented_dates += 1                     # a calendar date no gold item has: check by hand
            if i not in used:
                rows.append({"doc": doc, "extra": f"{it['who']}: {it['text']} ({it['due']})", "date": it["date"]})
        if args.judge:
            from evals.see.run import judge

            for it in items:
                passage = "\n\n".join(meta["chunks"][c["chunk_id"]] for c in it["cites"])
                claim = " ".join(x for x in (it["who"], it["text"], f"({it['due']})" if it["due"] else "") if x)
                lab = judge(claim, passage) or "unjudged"
                labels[lab] = labels.get(lab, 0) + 1
    res = {"documents": len(gold), "gold_items": total, "recall": round(found / max(total, 1), 4),
           "date_checks": date_n, "date_accuracy": round(date_ok / max(date_n, 1), 4),
           "dates_not_in_gold": invented_dates, "models": sorted(models)}
    if args.judge:
        judged = sum(v for k, v in labels.items() if k != "unjudged")
        res["judge_labels"] = labels
        res["precision"] = round((labels.get("yes", 0) + labels.get("partial", 0)) / max(judged, 1), 4)
    (HERE / "results.json").write_text(json.dumps({**res, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1))
    for r in rows:
        if r.get("found") is False or r.get("date_ok") is False:
            print("MISS", r)
        elif "extra" in r:
            print("EXTRA", r["doc"], r["extra"], r["date"])


if __name__ == "__main__":
    main()
