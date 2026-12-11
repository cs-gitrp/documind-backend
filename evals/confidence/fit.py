"""
R2 calibration: fit the confidence mapping on judged benchmark answers, and measure it honestly.

    python -m evals.confidence.fit

Data: the 54-question answer evals already judged (evals/benchmark/answers.json for fast answers,
answers-agent.json for the agent). Each answered (not abstained) answerable question is one example: its
correctness (1, 0.5, 0) and the two confidence signals of services/coverage.py, recomputed locally (fast-answer
retrieval is deterministic; the agent's cached passages are re-scored with the same reranker). No LLM calls.

Isotonic regression (pool adjacent violators) maps the raw score to P(correct). Quality is measured with
leave-one-out (each answer scored by a calibration fitted without it): Brier score against always predicting
the average, and reliability by bin. Writes services/data/confidence.json and evals/confidence/results.json.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def isotonic(xs: list[float], ys: list[float]) -> dict:
    """Pool adjacent violators: non-decreasing step function. Returns {"x": block starts, "p": block means}."""
    pts = sorted(zip(xs, ys, strict=True))
    blocks = [[x, y, 1] for x, y in pts]              # start x, mean y, weight
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][1] > blocks[i + 1][1]:
            a, b = blocks[i], blocks[i + 1]
            w = a[2] + b[2]
            blocks[i] = [a[0], (a[1] * a[2] + b[1] * b[2]) / w, w]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return {"x": [round(b[0], 4) for b in blocks], "p": [round(b[1], 4) for b in blocks], "n": [b[2] for b in blocks]}


def main() -> None:
    from evals.benchmark import run as bench  # isort: skip  (points INDEX_DIR at the benchmark's indexes first)
    import config  # noqa: F401  # isort: skip
    from evals.benchmark.answers import PIPELINE, Cache, _key  # isort: skip
    from services.coverage import calibrated, raw_score, signals  # isort: skip
    from services.retrieval import _rerank  # isort: skip

    bench.build_indexes()
    qs = {json.loads(line)["id"]: json.loads(line) for line in (bench.BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    cache = Cache("answers.json")
    rows = []
    for name, config_name in (("answers.json", "hybrid_rerank"), ("answers-agent.json", "agent")):
        d = json.loads((bench.BENCH / name).read_text(encoding="utf-8"))
        per = {p["id"]: p for p in d["per_question"]}
        for det in d["details"]:
            p, q = per[det["id"]], qs[det["id"]]
            if not p["answerable"] or p["abstained"] or p.get("correctness") is None:
                continue
            if config_name == "agent":
                hit = cache.get(_key("agent-answer", PIPELINE, q["doc"], q["question"])) or {}
                passages = [{"chunk": c["chunk"], "chunk_id": i} for i, c in enumerate(hit.get("chunks") or [])]
                # The app's own reranker call (one pair at a time, so scores match production).
                _rerank(q["question"], passages, top_k=len(passages))
                sources = [{"rerank_score": float(c["rerank_score"])} for c in sorted(passages, key=lambda c: c["chunk_id"])]
            else:
                sources = [{"rerank_score": float(c.get("rerank_score", 0))} for c in bench.retrieve(config_name, q, None)]
            if not sources:
                continue
            sig = signals(det["answer"], sources)
            rows.append({"id": det["id"], "pipeline": config_name, "y": float(p["correctness"]), "raw": raw_score(sig), **sig})
    xs, ys = [r["raw"] for r in rows], [r["y"] for r in rows]
    table = isotonic(xs, ys)

    # Leave-one-out predictions.
    loo = []
    for i in range(len(rows)):
        t = isotonic(xs[:i] + xs[i + 1:], ys[:i] + ys[i + 1:])
        loo.append(calibrated(xs[i], t))
    base = statistics.mean(ys)
    brier = statistics.mean((p - y) ** 2 for p, y in zip(loo, ys, strict=True))
    brier_base = statistics.mean((base - y) ** 2 for y in ys)
    bins = []
    for lo, hi in ((0, 0.6), (0.6, 0.85), (0.85, 1.01)):
        idx = [i for i, p in enumerate(loo) if lo <= p < hi]
        if idx:
            bins.append({"predicted": f"{lo:.2f}-{min(hi, 1):.2f}", "n": len(idx),
                         "mean_predicted": round(statistics.mean(loo[i] for i in idx), 3),
                         "observed": round(statistics.mean(ys[i] for i in idx), 3)})
    out = {"examples": len(rows), "by_pipeline": {k: sum(r["pipeline"] == k for r in rows) for k in ("hybrid_rerank", "agent")},
           "correct_rate": round(base, 3), "brier_loo": round(brier, 4), "brier_always_average": round(brier_base, 4),
           "reliability_loo": bins, "calibration": table, "rows": rows,
           "beats_baseline": brier < brier_base,
           "note": "Few wrong answers to learn from (the benchmark answers are mostly right). Not shown in the app "
                   "until it beats always predicting the average; refit with the verifier's support as a signal and "
                   "user feedback as labels."}
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    path = Path(config.__file__).parent / "services" / "data" / "confidence.json"
    # The app shows a confidence only if it predicts correctness better than always saying the average.
    path.write_text(json.dumps({"x": table["x"], "p": table["p"], "fitted_on": len(rows), "beats_baseline": brier < brier_base,
                                "brier_loo": round(brier, 4), "brier_always_average": round(brier_base, 4),
                                "source": "evals/confidence/fit.py"}, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
