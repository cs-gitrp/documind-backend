"""
C4 check: when does DocuMind continue on the web, and is what it adds right?

    python -m evals.web.run triggers     # offline: the trigger on saved benchmark answers (no LLM, no network)
    python -m evals.web.run providers    # search quality per source, no LLM (uses free-tier searches, cached)

triggers: the web step runs after an answer only when it is a "the document doesn't say" refusal or coverage
marks a part of the question not covered (services/web_lookup.gap). Scored on the saved answers of the
benchmark's answer eval (RAG and agent, evals/benchmark/answers*.json): a trigger on an answerable question is a
false trigger (target ~0: questions the document answers must never send anything to the web); on the
unanswerable questions a trigger is what we want (the conversation continues instead of ending).
providers: 30 hand-written questions a student might ask when their document mentions but doesn't explain
something (evals/web/questions.jsonl: terms and concepts tied to our fixture/benchmark documents, 3 unrelated
questions, 2 about made-up terms). For each source and combination, the top 5 passages after the same reranking
the app uses: fact recall (every gold fact group appears in the passages), reranker relevance, latency. On the
made-up terms a source should NOT return confident passages (max rerank reported).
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


CONFIGS = {"wikipedia": ["wikipedia"], "tavily": ["tavily"], "exa": ["exa"],
           "wikipedia+tavily": ["wikipedia", "tavily"], "wikipedia+exa": ["wikipedia", "exa"]}


def providers() -> dict:
    import statistics
    import time

    from services import web_lookup as W

    qs = [json.loads(x) for x in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    timing: dict[str, list[float]] = {}
    pages_by: dict[tuple[str, str], list] = {}
    for q in qs:                                   # one search per question and source (cached for the combinations)
        for name in ("wikipedia", "tavily", "exa"):
            t = time.perf_counter()
            try:
                pages_by[(q["id"], name)] = W._cached_search(name, q["question"])
            except Exception as e:  # noqa: BLE001
                print("search failed", name, q["id"], e, flush=True)
                pages_by[(q["id"], name)] = []
            timing.setdefault(name, []).append(time.perf_counter() - t)
    out = {"questions": len(qs), "search_seconds_median": {k: round(statistics.median(v), 2) for k, v in timing.items()},
           "configs": {}}
    for cfg, names in CONFIGS.items():
        rows = []
        for q in qs:
            pages = [pg for n in names for pg in pages_by[(q["id"], n)]]
            top = W.passages(q["question"], pages) if pages else []
            text = " ".join(p["chunk"].lower() for p in top)
            hit = bool(q["facts"]) and all(any(f in text for f in group) for group in q["facts"])
            rows.append({"id": q["id"], "kind": q["kind"], "facts_found": hit, "pages": len(pages),
                         "top1": round(float(top[0]["rerank_score"]), 3) if top else 0.0,
                         "top5_mean": round(statistics.mean(float(p["rerank_score"]) for p in top), 3) if top else 0.0,
                         "sites": sorted({p["site"] for p in top})})
            print(cfg, q["id"], rows[-1]["facts_found"], rows[-1]["top1"], rows[-1]["sites"], flush=True)
        real = [r for r in rows if r["kind"] != "fabricated"]
        fake = [r for r in rows if r["kind"] == "fabricated"]
        out["configs"][cfg] = {
            "fact_recall": round(sum(r["facts_found"] for r in real) / len(real), 4),
            "top1_rerank_mean": round(statistics.mean(r["top1"] for r in real), 3),
            "top5_rerank_mean": round(statistics.mean(r["top5_mean"] for r in real), 3),
            "no_results": sum(r["pages"] == 0 for r in real),
            "fabricated_max_rerank": [r["top1"] for r in fake],
            "rows": rows}
    return out


def main() -> None:
    import config  # noqa: F401

    part = sys.argv[1] if len(sys.argv) > 1 else "triggers"
    path = HERE / "results.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    res[part] = {"triggers": triggers, "providers": providers}[part]()
    path.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    if part == "triggers":
        print(json.dumps({k: {m: v for m, v in r.items() if m != "fired_rows"} for k, r in res[part].items()}, indent=1))
        for k, r in res[part].items():
            for row in r["fired_rows"]:
                print(k, row)
    else:
        r = res[part]
        print(json.dumps({"search_seconds_median": r["search_seconds_median"],
                          **{c: {m: v for m, v in x.items() if m != "rows"} for c, x in r["configs"].items()}}, indent=1))


if __name__ == "__main__":
    main()
