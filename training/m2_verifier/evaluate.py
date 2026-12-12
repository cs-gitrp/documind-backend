"""
Score M2 the way the app runs it (services/verifier.py on ONNX Runtime).

  VERIFIER_MODEL_DIR=training/m2_verifier/model python -m training.m2_verifier.evaluate [--llm-timing 10]

The app trusts only a confident "yes" (from `yes_at` in verifier.json, set by train.py's cross-validation); every other
claim goes to the LLM. Nothing here chooses anything: three sets the model never saw are scored once.
  test    the test split of pairs.jsonl (LLM labels): accuracy (target, PRD M2: >= 90%) and how often a trusted yes is right
  human   72 of those pairs labelled by hand: the model, the LLM, and the two together as the app uses them
  held    sentences copied from, or damaged versions of, passages in four documents that gave no training pair
Writes training/m2_verifier/results.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def interval(k: int, n: int) -> list[float]:
    """95% Wilson interval."""
    if not n:
        return [0.0, 1.0]
    p, z = k / n, 1.96
    mid, half = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [round(mid - half, 3), round(mid + half, 3)]


def rate(hits: list[bool]) -> dict:
    return {"right": sum(hits), "n": len(hits), "rate": round(sum(hits) / len(hits), 4) if hits else None, "ci": interval(sum(hits), len(hits))}


def score(rows: list[dict], key: str, said: list[str], conf: list[float], yes_at: float) -> dict:
    gold = [r[key] for r in rows]
    trusted = [g == "yes" for g, s, c in zip(gold, said, conf) if s == "yes" and c >= yes_at]
    true = [s == "yes" and c >= yes_at for g, s, c in zip(gold, said, conf) if g == "yes"]
    return {"accuracy": rate([g == s for g, s in zip(gold, said)]), "trusted_yes": rate(trusted), "true_claims_trusted": rate(true),
            "confusion": dict(Counter(f"{g}->{s}" for g, s in zip(gold, said) if g != s))}


def main() -> None:
    from services.verifier import Verifier
    from training.m2_verifier.augment import load_extra
    from training.m2_verifier.train import load, split

    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-timing", type=int, default=0, help="real LLM verifier calls to time")
    args = ap.parse_args()
    model = Verifier(Path(os.environ["VERIFIER_MODEL_DIR"]))
    sets = split()
    test, human, held = sets["test"], load("human_test.jsonl"), load_extra("held")
    model.judge("warm up the model", ["A warm-up passage."])
    ms: list[float] = []

    def judge(rows: list[dict]) -> tuple[list[str], list[float]]:
        out = []
        for r in rows:
            t = time.perf_counter()
            out.append(model.judge(r["claim"], [r["passage"]]))
            ms.append((time.perf_counter() - t) * 1000)
        return [v.label for v in out], [v.confidence for v in out]

    report: dict = {"sizes": {k: len(v) for k, v in sets.items()}, "yes_at": model.yes_at,
                    "teachers": dict(Counter(r.get("teacher", "?") for v in sets.values() for r in v)),
                    "test": score(test, "label", *judge(test), model.yes_at)}
    ms.sort()
    report["model_ms_per_claim"] = {"p50": round(ms[len(ms) // 2], 1), "p95": round(ms[int(len(ms) * 0.95)], 1)}
    if human:
        said, conf = judge(human)
        both = [s if s == "yes" and c >= model.yes_at else r["label"] for r, s, c in zip(human, said, conf)]
        report["human"] = {**score(human, "human_label", said, conf, model.yes_at), "llm": rate([r["human_label"] == r["label"] for r in human]),
                           "as_used": rate([r["human_label"] == b for r, b in zip(human, both)]),
                           "llm_calls_saved": round(sum(s == "yes" and c >= model.yes_at for s, c in zip(said, conf)) / len(human), 4)}
    if held:
        report["held"] = score(held, "label", *judge(held), model.yes_at)
    if args.llm_timing:
        import config  # noqa: F401  (loads .env)
        from services.structured import llm_verify_statements

        by_passage: dict[str, list[dict]] = {}
        for r in test:
            by_passage.setdefault(r["pid"], []).append(r)
        per_claim = []
        for rows in list(by_passage.values())[: args.llm_timing]:
            t = time.perf_counter()
            if llm_verify_statements([(r["claim"], [1]) for r in rows], [{"chunk": rows[0]["passage"]}]) is not None:
                per_claim.append((time.perf_counter() - t) * 1000 / len(rows))
        if per_claim:
            report["llm_ms_per_claim"] = round(statistics.median(per_claim), 1)
    (HERE / "results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
