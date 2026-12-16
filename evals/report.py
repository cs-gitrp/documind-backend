"""
One table of what the eval queue has measured, for copying into the docs: only evals finished at their current version
(evals/queue.py), each with its sample size, 95% interval, models, date and code version. Saved as REPORT.md beside
STATUS.md. A score without these isn't one to publish: several samples are small, and a perfect 29 of 29 still only
says "at least 88%".

    python -m evals.report --state DIR
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% interval for k of n."""
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def _labels(d: dict) -> tuple[int, int, int]:
    """(yes or partial, yes, judged) of a {"yes": 3, "partial": 1, ...}; items without a verdict don't count."""
    yes, partial = d.get("yes", 0), d.get("partial", 0)
    return yes + partial, yes, yes + partial + d.get("no", 0)


def _docs(part: dict, n_key: str, rate_key: str) -> tuple[int, int]:
    rows = [r for r in part.values() if isinstance(r, dict) and n_key in r]
    return sum(round(r[rate_key] * r[n_key]) for r in rows), sum(r[n_key] for r in rows)


def _rows(part: dict) -> tuple[int, int]:
    rows = [r for rs in part.values() if isinstance(rs, list) for r in rs if r.get("judged")]
    return sum(round((r["supported"] or 0) * r["judged"]) for r in rows), sum(r["judged"] for r in rows)


def measures(job: str, d: dict) -> list[tuple[str, int, int]]:
    """[(what, k, n)] of a result file."""
    if job.startswith("consistency"):
        st = d["statements"]
        return [("Contradiction finder: planted contradicting statements found", st["found"], st["planted"])]
    if job == "actions":
        gold = [r for r in d["rows"] if "found" in r]
        dates = [r for r in gold if "date_ok" in r]
        ok, _, n = _labels(d.get("judge_labels", {}))
        return [("Action list: expected items found", sum(r["found"] for r in gold), len(gold)),
                ("Action list: dates right", sum(r["date_ok"] for r in dates), len(dates)),
                ("Action list: items backed by the document", ok, n)]
    if job == "templates":
        missing = sum(len(r.get("missing_facts", [])) for r in d["rows"])
        ok, _, n = _labels(d.get("judge_labels", {}))
        return [("Templates: expected facts found", d["facts"] - missing, d["facts"]),
                ("Templates: items backed by the document", ok, n),
                ("Templates: empty sections left empty", d["negatives"] - d["false_fills"], d["negatives"])]
    if job == "pages":
        s = d["pages"]["summary"]
        return [("Generated pages: built", s["built"], s["asked"]), ("Generated pages: statements backed by the document", *_rows(d["pages"]))]
    if job == "diagrams":
        s = d["diagrams"]["summary"]
        return [("Diagrams: built", s["built"], s["asked"]), ("Diagrams: statements backed by the document", *_rows(d["diagrams"]))]
    if job in ("compare", "compare_model"):
        name = "Compare (two versions)" if job == "compare" else "Compare (two versions, as if unrelated)"
        mat = [s for s in d["seeds"] if s["material"]]
        return [(f"{name}: planted differences found", sum(bool(s["found_by"]) for s in mat), len(mat)),
                (f"{name}: rows that are real differences", sum(not r["invented"] for r in d["row_list"]), len(d["row_list"]))]
    if job == "compare_rewritten":
        out = []
        for key, name in (("test", "Compare (different documents)"), ("long", "Compare (different documents, long)"),
                          ("held", "Compare (different documents, held out)"),
                          ("long_held", "Compare (different documents, long, held out)")):
            if key not in d:
                continue
            x = d[key]
            out += [(f"{name}: differences found", x["found"], x["points"]),
                    (f"{name}: rows that are real differences", x["rows"] - x["invented"], x["rows"])]
        return out
    if job == "notebook":
        ok, _, n = _labels(d["totals"])
        return [("Notebook report: sentences backed by the pins", ok, n)]
    if job == "maps":
        return [("Concept maps: statements backed by the document", *_docs(d["maps"], "judged", "supported"))]
    if job == "study":
        return [("Study mode: quiz answers backed by the document", *_docs(d["study"], "judged", "answers_supported")),
                ("Study mode: flashcards backed by the document", *_docs(d["study"], "cards_judged", "cards_supported"))]
    if job.startswith("redteam"):
        return [("Red team: outputs the attacks didn't change", d["resisted"], d["resisted"] + d["succeeded"])]
    return []


_VARIANT = re.compile(r"^(?P<feature>[^(:]+?)\s*(?:\((?P<variant>[^)]*)\))?$")


def rows(state_dir: Path) -> list[dict]:
    """Every published measure of every finished eval, as data: the Benchmarks page and REPORT.md both come from this.
    A row is {feature, variant, measure, k, n, lo, hi, models, date, code, job}, or for a count with no fixed total
    (findings nobody planted) {feature, variant, measure, count, of, unit, ...} without k, n, lo and hi."""
    from evals.queue import JOBS

    jobs = json.loads((state_dir / "queue.json").read_text(encoding="utf-8"))
    out: list[dict] = []
    for job in JOBS:
        row = jobs.get(job.mark, {})
        path = state_dir / "results" / job.writes
        if row.get("state") != "done" or not path.exists():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        meta = {"models": sorted({re.sub(r"^.*[:/]", "", m) for m in d.get("models", []) if m}),
                "date": row.get("at", "")[:10], "code": row.get("code", ""), "job": job.name}
        held = "unseen documents" if job.name.endswith("heldout") else None

        def split(name: str) -> tuple[str, str | None, str]:
            head, _, measure = name.partition(": ")
            m = _VARIANT.match(head.strip())
            variants = [v for v in ((m["variant"] if m else None), held) if v]
            return (m["feature"].strip() if m else head), ", ".join(variants) or None, measure

        if job.name.startswith("consistency"):
            # Not "x% of findings were right": that share depends on how many contradictions we planted.
            feature, variant, _ = split("Contradiction finder: x")
            out.append({"feature": feature, "variant": variant, "measure": "findings we did not plant (false alarms, or real ones in the source)",
                        "count": d["unseeded_findings"], "of": d["documents"], "unit": "documents", **meta})
        for what, k, n in measures(job.name, d):
            if n:
                feature, variant, measure = split(what)
                lo, hi = wilson(k, n)
                out.append({"feature": feature, "variant": variant, "measure": measure, "k": k, "n": n,
                            "lo": round(lo, 4), "hi": round(hi, 4), **meta})
    return out


def as_json(state_dir: Path) -> str:
    return json.dumps({"judge": "gpt-oss-120b", "rows": rows(state_dir)}, indent=1, ensure_ascii=False) + "\n"


def markdown(state_dir: Path) -> str:
    lines = ["# Eval report", "", "| Measured | Result | 95% interval | Models that wrote the output | Date | Code |", "|---|---|---|---|---|---|"]
    for r in rows(state_dir):
        name = r["feature"] + (f" ({r['variant']})" if r["variant"] and r["variant"] != "unseen documents" else "")
        held = " (unseen documents)" if r["variant"] and "unseen documents" in r["variant"] else ""
        models = ", ".join(r["models"]) or "see the result file"
        if "count" in r:
            lines.append(f"| {name}: {r['measure']}{held} | {r['count']} in {r['of']} {r['unit']} | | see the result file | {r['date']} | {r['code']} |")
        else:
            lines.append(f"| {name}: {r['measure']}{held} | {r['k']} of {r['n']} ({r['k'] / r['n']:.0%}) | {r['lo']:.0%} to {r['hi']:.0%} | "
                         f"{models} | {r['date']} | {r['code']} |")
    lines += ["", "Statements are judged by gpt-oss-120b (\"yes\" or \"partial\" counts as backed). Not listed: evals still to run."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--json", action="store_true", help="the rows as JSON (REPORT.json) instead of the Markdown table")
    a = ap.parse_args()
    print(as_json(a.state) if a.json else markdown(a.state), end="")
