"""
C4 check: when does DocuMind continue on the web, and is what it adds right?

    python -m evals.web.run triggers     # offline: the trigger on saved benchmark answers (no LLM, no network)

triggers: the web step runs after an answer only when it is a "the document doesn't say" refusal or coverage
marks a part of the question not covered (services/web_lookup.gap). Scored on the saved answers of the
benchmark's answer eval (RAG and agent, evals/benchmark/answers*.json): a trigger on an answerable question is a
false trigger (target ~0: questions the document answers must never send anything to the web); on the
unanswerable questions a trigger is what we want (the conversation continues instead of ending).
Writes evals/web/results.json (merged by part).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmark"


def triggers() -> dict:
    from services import coverage
    from services.web_lookup import gap

    questions = {json.loads(x)["id"]: json.loads(x) for x in (BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
    out = {}
    for name, file in (("rag", "answers.json"), ("agent", "answers-agent.json")):
        details = json.loads((BENCH / file).read_text(encoding="utf-8"))["details"]
        rows = []
        for d in details:
            q = questions[d["id"]]
            rep = coverage.report(q["question"], d["answer"], [])
            fired = gap(q["question"], d["answer"], json.dumps(rep) if rep else None)
            rows.append({"id": d["id"], "answerable": bool(q["evidence"]), "fired": fired is not None,
                         "partial": bool(fired and fired[1]), "lookup": fired[0] if fired else None})
        ans = [r for r in rows if r["answerable"]]
        una = [r for r in rows if not r["answerable"]]
        out[name] = {"answerable": len(ans), "false_triggers": sum(r["fired"] for r in ans),
                     "false_trigger_rate": round(sum(r["fired"] for r in ans) / max(len(ans), 1), 4),
                     "unanswerable": len(una), "continued_on_web": sum(r["fired"] for r in una),
                     "fired_rows": [r for r in rows if r["fired"]]}
    return out


def main() -> None:
    import config  # noqa: F401

    part = sys.argv[1] if len(sys.argv) > 1 else "triggers"
    path = HERE / "results.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    res[part] = {"triggers": triggers}[part]()
    path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {m: v for m, v in r.items() if m != "fired_rows"} for k, r in res[part].items()}, indent=1))
    for k, r in res[part].items():
        for row in r["fired_rows"]:
            print(k, row)


if __name__ == "__main__":
    main()
