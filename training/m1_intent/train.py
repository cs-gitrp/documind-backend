"""
Train M1: SetFit on intfloat/multilingual-e5-small, export to ONNX (int8) + a JSON logistic-regression head.

Runs in the training environment (G:/chandan/.tools/trainenv locally, or a Kaggle/Colab notebook):

  python -m training.m1_intent.train            # train, export to training/m1_intent/model/, log to MLflow
  python -m training.m1_intent.train --publish  # also upload to the Hub (cs-hug/documind-intent)

The app reads model.onnx + tokenizer.json + head.json (services/intent.py), so it needs no torch. Scores
here are on the validation split and the hand-written test set; training/m1_intent/evaluate.py re-scores
the exported model through the app's own code and checks the benchmark questions.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from training.common import log_metrics, publish, tracked

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "model"
BASE = "intfloat/multilingual-e5-small"
PREFIX = "query: "            # e5 models expect it


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def macro_f1(gold: list[str], pred: list[str], labels: list[str]) -> tuple[float, dict]:
    per = {}
    for lbl in labels:
        tp = sum(g == lbl and p == lbl for g, p in zip(gold, pred))
        fp = sum(g != lbl and p == lbl for g, p in zip(gold, pred))
        fn = sum(g == lbl and p != lbl for g, p in zip(gold, pred))
        per[lbl] = 2 * tp / max(2 * tp + fp + fn, 1)
    return sum(per.values()) / len(labels), per


def export(model, labels: list[str], out: Path) -> None:
    """Transformer body -> ONNX (dynamic int8), tokenizer.json, and the head as plain numbers."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.mkdir(parents=True, exist_ok=True)
    body = model.model_body[0]
    body.tokenizer.save_pretrained(str(out / "tok"))
    (out / "tok" / "tokenizer.json").replace(out / "tokenizer.json")
    auto = body.auto_model.eval()
    enc = body.tokenizer(["query: hello there", "query: what is the rent"], padding=True, return_tensors="pt")
    fp32 = out / "model-fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(auto, (enc["input_ids"], enc["attention_mask"]), str(fp32),
                          input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"],
                          dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"},
                                        "last_hidden_state": {0: "b", 1: "t"}},
                          opset_version=17, dynamo=False)
    # Only the embedding table (most of the 118M parameters) is quantised: measured 4 Dec 2026, full dynamic
    # int8 cost 2.5 macro-F1 points on the test set (0.805 -> 0.780); embedding-only is lossless (0.809),
    # 182 MB instead of 471 MB.
    quantize_dynamic(str(fp32), str(out / "model.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    head = model.model_head
    classes = [str(c) for c in head.classes_]
    assert sorted(classes) == sorted(labels)
    (out / "head.json").write_text(json.dumps({"labels": classes, "prefix": PREFIX, "coef": head.coef_.tolist(),
                                               "intercept": head.intercept_.tolist(), "base": BASE}), encoding="utf-8")


def main() -> None:
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=5, help="contrastive pairs per example")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()

    from services.intent import LABELS

    labels = list(LABELS)
    rows = load("train.jsonl")
    rng = random.Random(0)
    rng.shuffle(rows)
    # Stratified 10% validation split.
    val, train = [], []
    seen: Counter = Counter()
    per_label = Counter(r["label"] for r in rows)
    for r in rows:
        (val if seen[r["label"]] < per_label[r["label"]] // 10 else train).append(r)
        seen[r["label"]] += 1
    test = load("test.jsonl")
    params = {"base": BASE, "train": len(train), "val": len(val), "test": len(test), "iterations": args.iterations,
              "epochs": args.epochs, "labels": labels, "train_per_label": dict(Counter(r["label"] for r in train))}
    print(params)

    with tracked("m1-intent", f"setfit-e5small-it{args.iterations}", params):
        model = SetFitModel.from_pretrained(BASE, labels=labels)
        ds = Dataset.from_list([{"text": PREFIX + r["text"], "label": r["label"]} for r in train])
        targs = TrainingArguments(batch_size=32, num_epochs=args.epochs, num_iterations=args.iterations,
                                  body_learning_rate=2e-5, head_learning_rate=1e-2, seed=0, show_progress_bar=True,
                                  output_dir=str(HERE / ".checkpoints"))
        trainer = Trainer(model=model, args=targs, train_dataset=ds)
        t0 = time.time()
        trainer.train()
        train_min = (time.time() - t0) / 60
        report = {"train_minutes": round(train_min, 1)}
        for name, split in (("val", val), ("test", test)):
            pred = [str(p) for p in model.predict([PREFIX + r["text"] for r in split])]
            f1, per = macro_f1([r["label"] for r in split], pred, labels)
            report[name] = {"macro_f1": round(f1, 4), "per_label": {k: round(v, 3) for k, v in per.items()},
                            "accuracy": round(sum(p == r["label"] for p, r in zip(pred, split)) / len(split), 4)}
            log_metrics({f"{name}_macro_f1": f1, f"{name}_accuracy": report[name]["accuracy"]})
        print(json.dumps(report, indent=1))
        export(model, labels, OUT)
        (OUT / "train_report.json").write_text(json.dumps({**params, **report}, indent=1), encoding="utf-8")
        log_metrics({"onnx_mb": (OUT / "model.onnx").stat().st_size / 1e6})
    if args.publish:
        publish(OUT, "documind-intent", ["model.onnx", "tokenizer.json", "head.json"], dry_run=False)
    np.set_printoptions(precision=3)


if __name__ == "__main__":
    main()
