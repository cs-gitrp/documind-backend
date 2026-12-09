"""
2.1 step D3: is a report written from pins faithful to the pins? (docs/product/PLAN-2.1.md)

Three seeded notebooks from the benchmark corpus (evals/benchmark/.index): passages picked by keyword, as a reader
would pin them, plus one off-topic pin in the third. Each notebook goes through services/notebook_report.py
with the real models, then a separate strict check (the "judge" role, not the report's own verifier) labels
every kept sentence against the pins it cites.

  cited        every sentence cites at least one pin (by construction; checked)
  supported    sentences the strict check finds supported or partly supported by their cited pins
  pins used    pins the report cites (the off-topic pin should not be needed)

    python -m evals.notebook.run [--write]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INDEX = next((p for p in (ROOT / "evals" / "benchmark" / ".index",                   # built by evals.benchmark.run;
                           ROOT.parent / "documind-backend" / "evals" / "benchmark" / ".index")  # worktrees: the main checkout's
              if (p / "nist-csf-2.0_meta.json").exists()), ROOT / "evals" / "benchmark" / ".index")
NOTEBOOKS = [
    ("CSF: governance", [("nist-csf-2.0", ["GOVERN", "governance"], 5)]),
    ("AI RMF: trustworthiness", [("nist-ai-rmf-1.0", ["trustworth", "valid and reliable", "accountab"], 5)]),
    ("Mixed: managing risk", [("nist-csf-2.0", ["risk management strateg"], 2), ("nist-ai-rmf-1.0", ["risk tolerance"], 2),
                              ("northwind-q3-2026", ["revenue"], 1)]),
]
JUDGE = """For each numbered statement, decide strictly whether the pins it cites support it: "yes" if they state
it, "partial" if they support part of it, "no" if the statement adds anything they don't say.

Pins:
{pins}

Statements:
{statements}

Return ONLY JSON: {{"results": [{{"id": 1, "supported": "yes" | "partial" | "no", "why": "short"}}]}}"""


def _pins(spec):
    from models.database import Pin

    out = []
    for name, words, n in spec:
        meta = json.loads((INDEX / f"{name}_meta.json").read_text(encoding="utf-8"))
        pages = meta.get("pages") or [1] * len(meta["chunks"])
        hits = [i for i, c in enumerate(meta["chunks"]) if any(w.lower() in c.lower() for w in words)]
        step = max(1, len(hits) // n) if hits else 1
        for i in hits[::step][:n]:
            out.append(Pin(id=f"{name}:{i}", kind="passage", text=meta["chunks"][i], doc_name=name, page=pages[i], chunk_id=i))
    return out


def judge(report: dict, pins: list) -> list[str]:
    from services.claim_check import parse_json_object
    from services.llm_router import complete

    sents = [x for s in report["sections"] for x in s["sentences"]]
    block = "\n\n".join(f"[{i}] {p.text[:2500]}" for i, p in enumerate(pins, 1))
    lines = "\n".join(f"{i}. {x['text']} (cites: {', '.join(map(str, x['cites']))})" for i, x in enumerate(sents, 1))
    raw, _ = complete("judge", [{"role": "user", "content": JUDGE.format(pins=block, statements=lines)}], temperature=0.0, max_tokens=3000)
    got = {r.get("id"): r.get("supported") for r in (parse_json_object(raw) or {}).get("results", []) if isinstance(r, dict)}
    return [got.get(i, "unjudged") for i in range(1, len(sents) + 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / "documind-backend" / ".env")
    from services import notebook_report

    rows, totals = [], {"sentences": 0, "cited": 0, "yes": 0, "partial": 0, "no": 0, "unjudged": 0}
    models = set()
    for title, spec in NOTEBOOKS:
        pins = _pins(spec)
        rep = notebook_report.write(pins)
        models.update(rep["models"])
        labels = judge(rep, pins)
        sents = [x for s in rep["sections"] for x in s["sentences"]]
        for x, lab in zip(sents, labels):
            totals["sentences"] += 1
            totals["cited"] += bool(x["cites"])
            totals[lab if lab in totals else "unjudged"] += 1
        off_topic = [i for i, p in enumerate(pins, 1) if p.doc_name == "northwind-q3-2026"]
        used = sorted({n for x in sents for n in x["cites"]})
        rows.append({"notebook": title, "pins": len(pins), "pins_used": used, "off_topic_pin_used": bool(set(off_topic) & set(used)),
                     "stats": rep["stats"], "sentences": [{**x, "judged": lab} for x, lab in zip(sents, labels)],
                     "markdown": rep["markdown"]})
        print(f"{title}: {len(pins)} pins, {len(sents)} sentences, judged {dict((k, labels.count(k)) for k in set(labels))}, "
              f"dropped {rep['stats']['dropped_uncited']} uncited / {rep['stats']['dropped_unsupported']} unsupported")
    n = max(1, totals["sentences"])
    result = {"cited": totals["cited"] / n, "supported": round((totals["yes"] + totals["partial"]) / n, 3),
              "fully_supported": round(totals["yes"] / n, 3), "totals": totals, "models": sorted(models), "notebooks": rows}
    print(json.dumps({k: v for k, v in result.items() if k != "notebooks"}, indent=1))
    for r in rows:
        for x in r["sentences"]:
            if x["judged"] == "no":
                print("UNSUPPORTED", r["notebook"], "|", x["text"][:160], x["cites"])
    if args.write:
        (HERE / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
