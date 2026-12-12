"""
D5 check: is the text imported from popular sites clean? (PRD D5: clean text for >= 90% of a test set.)

    python -m evals.url_import.run

evals/url_import/sites.json: 14 pages of different kinds (encyclopedia, documentation, blog, government, fact sheet,
paper abstract, README, long article, plain text, PDF). Clean = fetched through the SSRF-guarded client, every
"must" phrase present (the page's real content) and no "must_not" phrase (navigation, cookie banners, sign-in
prompts). PDFs only need to arrive as PDF (they go through normal PDF ingestion). Sites marked "held-out" were added
after the extraction was adjusted on the others, to check the adjustment generalises. Writes results.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    import config  # noqa: F401  (loads .env: the contact User-Agent)
    from services import url_import as U

    sites = json.loads((HERE / "sites.json").read_text(encoding="utf-8"))
    rows = []
    for s in sites:
        t = time.perf_counter()
        row = {"url": s["url"], "kind": s["kind"], "set": s.get("set", "tuning")}
        try:
            f = U.fetch(s["url"])
            row["type"] = f.content_type
            if f.content_type == "pdf":
                row["clean"] = f.body[:5] == b"%PDF-"
            else:
                title, text = U.extract(f)
                low = text.lower()
                missing = [m for m in s["must"] if m.lower() not in low]
                leaked = [m for m in s["must_not"] if m.lower() in low]
                row.update(title=title, words=len(text.split()), missing=missing, leaked=leaked,
                           clean=not missing and not leaked)
        except U.ImportRefused as e:
            row.update(clean=False, error=str(e))
        row["seconds"] = round(time.perf_counter() - t, 1)
        rows.append(row)
        print(("CLEAN" if row["clean"] else "NOT CLEAN"), s["url"], {k: row.get(k) for k in ("type", "words", "missing", "leaked", "error")}, flush=True)
    def rate(rs):
        return {"sites": len(rs), "clean": sum(r["clean"] for r in rs), "clean_rate": round(sum(r["clean"] for r in rs) / max(len(rs), 1), 4)}
    res = {"all": rate(rows), "tuning_set": rate([r for r in rows if r["set"] == "tuning"]),
           "held_out": rate([r for r in rows if r["set"] == "held-out"]), "target": 0.9,
           "note": "The .gov banner filter was added after the tuning set showed the leak; held-out sites check it generalises.",
           "rows": rows}
    (HERE / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


if __name__ == "__main__":
    main()
