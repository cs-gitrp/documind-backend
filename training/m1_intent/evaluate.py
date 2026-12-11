"""
Score M1 the way the app runs it (services/intent.py on ONNX Runtime) against the rules baseline.

  INTENT_MODEL_DIR=training/m1_intent/model python -m training.m1_intent.evaluate

1. Hand-written test set (training/m1_intent/data/test.jsonl, never trained on): macro-F1 per language,
   model vs rules, with a paired bootstrap CI on the difference.
2. Benchmark check (the 54 questions, used only here): a "misroute" sends a question away from the answer
   pipeline. Single-hop questions must route to fact; multi-hop ones to fact or multi_part.
3. Latency on CPU (one message at a time, like the app).
Writes training/m1_intent/results.json.
"""

from __future__ import annotations

import json
import os
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _f1(gold: list[str], pred: list[str], labels: tuple[str, ...]) -> tuple[float, dict]:
    per = {}
    for lbl in labels:
        tp = sum(g == lbl and p == lbl for g, p in zip(gold, pred))
        fp = sum(g != lbl and p == lbl for g, p in zip(gold, pred))
        fn = sum(g == lbl and p != lbl for g, p in zip(gold, pred))
        per[lbl] = round(2 * tp / max(2 * tp + fp + fn, 1), 3)
    return round(sum(per.values()) / len(labels), 4), per


def main() -> None:
    from services import intent

    assert os.getenv("INTENT_MODEL_DIR"), "set INTENT_MODEL_DIR to the exported model folder"
    model = intent.get_model()
    assert model is not None, "model failed to load"
    labels = intent.LABELS

    test = [json.loads(line) for line in (HERE / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [r["text"] for r in test]
    m_pred, conf, ms = [], [], []
    model.probs(["warm up"])
    for t in texts:
        t0 = time.perf_counter()
        p = model.probs([t])[0]
        ms.append((time.perf_counter() - t0) * 1000)
        m_pred.append(intent.settle(model.labels[int(p.argmax())], t))
        conf.append(float(p.max()))
    r_pred = [intent.rules(t) for t in texts]
    gold = [r["label"] for r in test]

    report: dict = {"test_size": len(test), "by_language": {}}
    for lang in ("en", "hi", "hinglish", "all"):
        idx = [i for i, r in enumerate(test) if lang == "all" or r["lang"] == lang]
        g = [gold[i] for i in idx]
        mf, mper = _f1(g, [m_pred[i] for i in idx], labels)
        rf, rper = _f1(g, [r_pred[i] for i in idx], labels)
        report["by_language"][lang] = {"n": len(idx), "model_macro_f1": mf, "rules_macro_f1": rf,
                                       "model_per_label": mper, "rules_per_label": rper}
    # Paired bootstrap over test messages for the macro-F1 difference.
    rng = random.Random(0)
    diffs = []
    n = len(test)
    for _ in range(2000):
        s = [rng.randrange(n) for _ in range(n)]
        g = [gold[i] for i in s]
        diffs.append(_f1(g, [m_pred[i] for i in s], labels)[0] - _f1(g, [r_pred[i] for i in s], labels)[0])
    diffs.sort()
    report["macro_f1_difference"] = {"mean": round(statistics.mean(diffs), 4), "lo": round(diffs[50], 4),
                                     "hi": round(diffs[1949], 4), "significant": diffs[50] > 0 or diffs[1949] < 0}
    # Routing level (what the user experiences, services/routing.py): an answerable message that gets no
    # answer (sent to the canned small-talk reply) is the costly mistake. The router only gives the canned
    # reply when the small-talk patterns agree, whatever the model says.
    from services.conversation import smalltalk_kind

    def canned(i: int, pred: str) -> bool:
        return pred == "smalltalk" and bool(smalltalk_kind(texts[i]))

    answerable = [i for i, g in enumerate(gold) if g != "smalltalk"]
    report["routing"] = {
        "answerable": len(answerable),
        "no_answer_model_alone": sum(m_pred[i] == "smalltalk" for i in answerable),
        "no_answer_routed": sum(canned(i, m_pred[i]) for i in answerable),
        "no_answer_rules": sum(r_pred[i] == "smalltalk" for i in answerable),
        "smalltalk_replied": sum(canned(i, m_pred[i]) for i, g in enumerate(gold) if g == "smalltalk"),
        "smalltalk_total": sum(g == "smalltalk" for g in gold),
    }
    report["confusions"] = [{"text": t, "gold": g, "model": p, "confidence": round(c, 2)}
                            for t, g, p, c in zip(texts, gold, m_pred, conf) if g != p]

    bench = [json.loads(line) for line in (ROOT / "evals" / "benchmark" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    mis_model, mis_rules = [], []
    for q in bench:
        ok = {"fact", "multi_part"} if q["type"] == "multi_hop" else {"fact"}
        mp = intent.settle(model.labels[int(model.probs([q["question"]])[0].argmax())], q["question"])
        rp = intent.rules(q["question"])
        if mp not in ok:
            mis_model.append({"id": q["id"], "type": q["type"], "question": q["question"], "routed": mp})
        if rp not in ok:
            mis_rules.append({"id": q["id"], "question": q["question"], "routed": rp})
    report["benchmark"] = {"questions": len(bench), "model_misroutes": len(mis_model), "rules_misroutes": len(mis_rules),
                           "model_misrouted": mis_model, "rules_misrouted": mis_rules,
                           "multi_hop_to_agent": sum(model.labels[int(model.probs([q['question']])[0].argmax())] == "multi_part"
                                                     for q in bench if q["type"] == "multi_hop")}
    ms.sort()
    report["latency_ms"] = {"p50": round(ms[len(ms) // 2], 1), "p95": round(ms[int(len(ms) * 0.95)], 1)}
    report["model_mb"] = round((Path(os.environ["INTENT_MODEL_DIR"]) / "model.onnx").stat().st_size / 1e6, 1)
    (HERE / "results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("confusions",)} | {
        "by_language": {k: {"model": v["model_macro_f1"], "rules": v["rules_macro_f1"]} for k, v in report["by_language"].items()},
        "benchmark": {k: v for k, v in report["benchmark"].items() if not k.endswith("misrouted")}}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
