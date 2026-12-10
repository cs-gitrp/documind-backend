"""
Score M2 the way the app runs it (services/verifier.py on ONNX Runtime).

  VERIFIER_MODEL_DIR=training/m2_verifier/model python -m training.m2_verifier.evaluate [--llm-timing 10]

1. Agreement with the LLM verifier on held-out passages (test split): 3-way accuracy, macro-F1, Cohen's kappa,
   and supported-vs-not. Target (PRD M2): >= 90%.
2. Confidence threshold, chosen on the validation split only: the lowest threshold whose confident verdicts
   agree with the LLM >= 95%. Reported on test: share of claims the model decides (no LLM call) and their
   agreement.
3. Hand-labelled set (data/human_test.jsonl, 200 pairs from test passages): accuracy against the human label
   for the LLM alone, the model alone, and the shipped hybrid (model when confident, LLM otherwise).
4. Speed per claim: model vs the LLM verifier (timed on a few real calls). Target: >= 10x faster.
Writes training/m2_verifier/results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = ("yes", "partial", "no")


def _acc(g: list[str], p: list[str]) -> float:
    return round(sum(a == b for a, b in zip(g, p)) / max(len(g), 1), 4)


def _bin(lbl: str) -> str:
    return "supported" if lbl in ("yes", "partial") else "no"


def _macro_f1(g: list[str], p: list[str]) -> float:
    f = []
    for lbl in LABELS:
        tp = sum(a == lbl and b == lbl for a, b in zip(g, p))
        fp = sum(a != lbl and b == lbl for a, b in zip(g, p))
        fn = sum(a == lbl and b != lbl for a, b in zip(g, p))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return round(sum(f) / len(f), 4)


def _kappa(g: list[str], p: list[str]) -> float:
    n = len(g)
    po = sum(a == b for a, b in zip(g, p)) / n
    cg, cp = Counter(g), Counter(p)
    pe = sum(cg[lbl] * cp[lbl] for lbl in LABELS) / (n * n)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def _verdicts(model, rows: list[dict]) -> tuple[list[str], list[float], list[float]]:
    labels, conf, ms = [], [], []
    model.judge("warm up the model", ["A warm-up passage."])
    for r in rows:
        t = time.perf_counter()
        v = model.judge(r["claim"], [r["passage"]])
        ms.append((time.perf_counter() - t) * 1000)
        labels.append(v.label)
        conf.append(v.confidence)
    return labels, conf, ms


def main() -> None:
    from services.verifier import Verifier
    from training.m2_verifier.train import load, split

    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-timing", type=int, default=10, help="real LLM verifier calls to time (0 to skip)")
    args = ap.parse_args()
    model = Verifier(Path(os.environ["VERIFIER_MODEL_DIR"]))
    sets = split()
    report: dict = {"sizes": {k: len(v) for k, v in sets.items()},
                    "label_mix_test": dict(Counter(r["label"] for r in sets["test"])),
                    "teachers": dict(Counter(r.get("teacher", "?") for r in sets["train"] + sets["val"] + sets["test"]))}

    # 2. Threshold on validation.
    vp, vc, _ = _verdicts(model, sets["val"])
    vg = [r["label"] for r in sets["val"]]
    threshold = 1.0
    for t in [x / 100 for x in range(50, 100)]:
        sel = [i for i, c in enumerate(vc) if c >= t]
        if len(sel) >= 20 and _acc([vg[i] for i in sel], [vp[i] for i in sel]) >= 0.95:
            threshold = t
            break
    report["threshold"] = {"value": threshold, "chosen_on": "val", "rule": "lowest with >= 95% agreement on confident verdicts"}

    # 1. Agreement on test.
    tp, tc, tms = _verdicts(model, sets["test"])
    tg = [r["label"] for r in sets["test"]]
    sel = [i for i, c in enumerate(tc) if c >= threshold]
    report["agreement_test"] = {
        "accuracy": _acc(tg, tp), "macro_f1": _macro_f1(tg, tp), "kappa": _kappa(tg, tp),
        "supported_vs_not": _acc([_bin(x) for x in tg], [_bin(x) for x in tp]),
        "confident_share": round(len(sel) / len(tg), 4),
        "confident_accuracy": _acc([tg[i] for i in sel], [tp[i] for i in sel]),
        "confusion": dict(Counter(f"{g}->{p}" for g, p in zip(tg, tp) if g != p)),
    }
    tms.sort()
    report["model_ms_per_claim"] = {"p50": round(tms[len(tms) // 2], 1), "p95": round(tms[int(len(tms) * 0.95)], 1)}

    # 3. Hand-labelled set.
    human = load("human_test.jsonl")
    if human:
        hp, hc, _ = _verdicts(model, human)
        hg = [r["human_label"] for r in human]
        hl = [r["label"] for r in human]                      # the LLM teacher's label
        hybrid = [p if c >= threshold else llm for p, c, llm in zip(hp, hc, hl)]
        report["human_test"] = {
            "n": len(human), "llm_vs_human": _acc(hg, hl), "model_vs_human": _acc(hg, hp), "hybrid_vs_human": _acc(hg, hybrid),
            "llm_vs_human_binary": _acc([_bin(x) for x in hg], [_bin(x) for x in hl]),
            "model_vs_human_binary": _acc([_bin(x) for x in hg], [_bin(x) for x in hp]),
            "hybrid_vs_human_binary": _acc([_bin(x) for x in hg], [_bin(x) for x in hybrid]),
            "llm_calls_saved": round(sum(c >= threshold for c in hc) / len(hc), 4),
        }

    # 4. LLM speed on real calls (one passage's claims per call, like the app's batched check).
    if args.llm_timing:
        import config  # noqa: F401  (loads .env)
        from services.structured import llm_verify_statements

        by_pid: dict[str, list[dict]] = {}
        for r in sets["test"]:
            by_pid.setdefault(r["pid"], []).append(r)
        per_claim = []
        for rows in list(by_pid.values())[: args.llm_timing]:
            t = time.perf_counter()
            out = llm_verify_statements([(r["claim"], [1]) for r in rows], [{"chunk": rows[0]["passage"]}])
            if out is not None:
                per_claim.append((time.perf_counter() - t) * 1000 / len(rows))
        if per_claim:
            llm = statistics.median(per_claim)
            report["llm_ms_per_claim"] = round(llm, 1)
            report["speedup"] = round(llm / report["model_ms_per_claim"]["p50"], 1)
    (HERE / "results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
