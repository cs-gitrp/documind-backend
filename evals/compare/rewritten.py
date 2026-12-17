"""
Compare on documents written separately (rewritten_pairs.py): does it find what differs, and leave alone what is only
said in other words? The edited copies in run.py are the easy case: their wording is identical outside the edits.

  found      real differences (and points only one side covers) with a row that states both values       target >= 80%
  invented   rows about anything else: the same fact in other words, or nothing at all                   target 0

    python -m evals.compare.rewritten [--set tune|test|long|held|long_held] [--write]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def chunks(text: str) -> list[dict]:
    from evals.compare.run import chunk

    return chunk({1: text})


def points(pair: dict) -> list[dict]:
    out = [{"name": n, "kind": "differs", "key": k, "a": a, "b": b} for n, k, a, b in pair["differs"]]
    return out + [{"name": n, "kind": side, "key": k} for side in ("only_a", "only_b") for n, k in pair[side]]


def about(row: dict, point: dict) -> bool:
    """The row states this point: its subject, and for a difference each document's own value on its own side."""
    sides = {s: (row.get(s) or {}).get("text", "") for s in "ab"}
    everything = " ".join([row["topic"], row["difference"], *sides.values()])
    if not re.search(point["key"], everything, re.I):
        return False
    if point["kind"] == "differs":
        return bool(re.search(point["a"], sides["a"], re.I) and re.search(point["b"], sides["b"], re.I))
    return row["kind"] in (point["kind"], "differs")


def score(pair: dict, rows: list[dict]) -> dict:
    todo = points(pair)
    found = [p["name"] for p in todo if any(about(r, p) for r in rows)]
    invented = [r for r in rows if not any(about(r, p) for p in todo)]
    return {"points": len(todo), "found": found, "missed": [p["name"] for p in todo if p["name"] not in found], "rows": len(rows),
            "invented": [{"topic": r["topic"], "kind": r["kind"], "difference": r["difference"],
                          "a": (r.get("a") or {}).get("text"), "b": (r.get("b") or {}).get("text")} for r in invented]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("tune", "test", "long", "held", "long_held"), default=None)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT.parent / "documind-backend" / ".env")
    from evals.compare.rewritten_pairs import HELD, PAIRS, long_pair
    from services import doc_compare

    result: dict = {"pairs": {}, "models": []}
    for pair in (p for p in [*PAIRS, long_pair(PAIRS), *HELD, long_pair(HELD, "long_held")] if args.set in (None, p["set"])):
        out = doc_compare.compare(chunks(pair["a"]), chunks(pair["b"]), pair["a_name"], pair["b_name"])
        s = {"set": pair["set"], **score(pair, out["rows"]), "stats": out["stats"], "row_list": out["rows"]}
        result["pairs"][pair["id"]] = s
        result["models"] = sorted({*result["models"], *out["models"]})
        print(f"{pair['id']} ({pair['set']}): found {len(s['found'])}/{s['points']}, {s['rows']} rows, {len(s['invented'])} invented "
              f"| missed {s['missed']}", flush=True)
        for r in s["invented"]:
            print("   INVENTED", r["kind"], "|", r["topic"], "|", r["difference"][:200], flush=True)
    for name in ("tune", "test", "long", "held", "long_held"):
        ps = [p for p in result["pairs"].values() if p["set"] == name]
        if ps:
            n, k = sum(p["points"] for p in ps), sum(len(p["found"]) for p in ps)
            result[name] = {"points": n, "found": k, "recall": round(k / n, 3), "rows": sum(p["rows"] for p in ps),
                            "invented": sum(len(p["invented"]) for p in ps)}
            print(name, result[name])
    print("models", result["models"])
    unread = [k for k, p in result["pairs"].items() if p["stats"].get("batches_failed")]
    if unread:   # part of a comparison was never read (models busy): that is no measure of quality, so record nothing
        raise SystemExit(f"parts could not be read in {unread}; nothing written, run again")
    if args.write:
        (HERE / "results-rewritten.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
