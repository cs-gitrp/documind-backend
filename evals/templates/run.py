"""
D2 check: fill each template on hand-written fixture documents and score it against a gold file.

    python -m evals.templates.run              # production model routing
    python -m evals.templates.run --judge      # also an independent LLM judge of every item (more quota)

Fixtures (evals/templates/fixtures/*.txt) are fictional and written for this eval; gold.json lists, per
section, whether the document covers it and short facts the section must contain. Two pairs use the wrong
template (a lease as a paper, a paper as a contract): every section there must come back not_found.

Metrics: section status accuracy; fact recall (gold facts present in the section's items); false fills
(a section the document doesn't cover that came back with items: the failure that matters most);
with --judge, item precision against the cited passages. Writes evals/templates/results.json.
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
os.environ["INDEX_DIR"] = str(HERE / ".index")          # before config is imported
sys.path.insert(0, str(ROOT))


def _norm(s: str) -> str:
    # models write "90\u2011day" with a non-breaking hyphen and "\u2019" for an apostrophe: the same words
    return " ".join(re.sub("[\u2010-\u2015\u2212]", "-", s.lower().replace("\u2019", "'")).split())


def main() -> None:
    import config  # noqa: F401  (loads .env; INDEX_DIR above wins)
    from services import jobs, templates
    from services.ingestion import run_ingestion

    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    gold = json.loads((HERE / "gold.json").read_text(encoding="utf-8"))["runs"]
    (HERE / ".index").mkdir(exist_ok=True)
    for doc in sorted({r["doc"] for r in gold}):
        if not (HERE / ".index" / f"{Path(doc).stem}_meta.json").exists():
            run_ingestion(str(HERE / "fixtures" / doc), "txt", Path(doc).stem, 1024, 128)
    rows, status_ok, status_n, facts_hit, facts_n, false_fills, unavailable = [], 0, 0, 0, 0, 0, 0
    labels: dict[str, int] = {}
    models: set[str] = set()
    for run in gold:
        doc_id = Path(run["doc"]).stem
        try:
            built = templates.build(doc_id, run["doc"], run["template"], lambda *a, **k: None)
        except jobs.UserFacingError as e:
            # Every model is out of quota: stop without writing a misleading result (rerun later).
            print(f"stopping at {run['doc']} / {run['template']}: {e}", flush=True)
            return
        out = built.payload
        models.update(built.models)
        meta = json.loads((HERE / ".index" / f"{doc_id}_meta.json").read_text(encoding="utf-8"))
        for s in out["sections"]:
            g = run["sections"][s["id"]]
            if s["status"] == "unavailable":
                unavailable += 1
                rows.append({"doc": run["doc"], "template": run["template"], "section": s["id"], "status": "unavailable"})
                continue
            status_n += 1
            want = "found" if g["found"] else "not_found"
            status_ok += s["status"] == want
            if not g["found"] and s["status"] == "found":
                false_fills += 1
            text = _norm(" ".join(it["text"] for it in s["items"]))
            missing = [f for f in g.get("facts", []) if _norm(f) not in text]
            facts_n += len(g.get("facts", []))
            facts_hit += len(g.get("facts", [])) - len(missing)
            row = {"doc": run["doc"], "template": run["template"], "section": s["id"], "want": want, "status": s["status"],
                   "missing_facts": missing, "items": [it["text"] for it in s["items"]]}
            if args.judge:
                from evals.see.run import judge

                row["judged"] = []
                for it in s["items"]:
                    passage = "\n\n".join(meta["chunks"][c["chunk_id"]] for c in it["cites"])
                    lab = judge(it["text"], passage) or "unjudged"
                    labels[lab] = labels.get(lab, 0) + 1
                    row["judged"].append(lab)
            rows.append(row)
    res = {"runs": len(gold), "sections_scored": status_n, "sections_unavailable": unavailable,
           "status_accuracy": round(status_ok / max(status_n, 1), 4), "fact_recall": round(facts_hit / max(facts_n, 1), 4),
           "facts": facts_n, "false_fills": false_fills,
           "negatives": sum(1 for r in gold for g in r["sections"].values() if not g["found"]), "models": sorted(models)}
    if args.judge:
        judged = sum(v for k, v in labels.items() if k != "unjudged")
        res["judge_labels"] = labels
        res["item_precision"] = round((labels.get("yes", 0) + labels.get("partial", 0)) / max(judged, 1), 4)
    (HERE / "results.json").write_text(json.dumps({**res, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=1))
    for r in rows:
        if r.get("status") != r.get("want") or r.get("missing_facts"):
            print("CHECK", r["doc"], r["template"], r["section"], r.get("want"), r["status"], r.get("missing_facts"))


if __name__ == "__main__":
    main()
