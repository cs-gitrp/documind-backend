"""
Train M2: fine-tune cross-encoder/nli-deberta-v3-xsmall on (passage, claim) -> yes / partial / no, the labels
of the app's LLM verifier (training/m2_verifier/generate.py).

  python -m training.m2_verifier.train            (training environment; ~20 min on a 6-core CPU)

Splits are by passage so no passage is in two splits:
  train 70%  ·  val 10% (LLM labels: model selection, confidence threshold)  ·  test 20% (LLM labels)
and data/human_test.jsonl: 200 pairs from the test passages, labelled by hand (written by `split`).
The NLI head is reused: contradiction -> no, entailment -> yes, neutral -> partial.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

from training.common import log_metrics, tracked

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CKPT = HERE / ".checkpoints"
BASE = "cross-encoder/nli-deberta-v3-xsmall"
LABEL2ID = {"no": 0, "yes": 1, "partial": 2}          # the base head's contradiction / entailment / neutral
MAX_LEN = 384


def load(name: str) -> list[dict]:
    path = DATA / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def bucket(pid: str) -> str:
    """A passage's split, fixed by its id: adding data never moves a passage (or the hand-labelled pairs)."""
    import hashlib

    h = int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16) % 10
    return "test" if h in (0, 1) else "val" if h == 2 else "train"


def split() -> dict[str, list[dict]]:
    """Passage-level split of data/pairs.jsonl into train (70%) / val (10%) / test (20%: room for 200 hand-labelled pairs)."""
    parts: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for r in load("pairs.jsonl"):
        if r["label"] in LABEL2ID:
            parts[bucket(r["pid"])].append(r)
    return parts


def macro_f1(gold: list[str], pred: list[str]) -> float:
    f1s = []
    for lbl in LABEL2ID:
        tp = sum(g == lbl and p == lbl for g, p in zip(gold, pred))
        fp = sum(g != lbl and p == lbl for g, p in zip(gold, pred))
        fn = sum(g == lbl and p != lbl for g, p in zip(gold, pred))
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return sum(f1s) / len(f1s)


def main() -> None:
    import numpy as np
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    torch.manual_seed(0)

    sets = split()
    print({k: (len(v), dict(Counter(r["label"] for r in v))) for k, v in sets.items()})
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE)
    id2label = {v: k for k, v in LABEL2ID.items()}

    def batches(rows: list[dict], shuffle: bool, seed: int = 0):
        idx = list(range(len(rows)))
        if shuffle:
            random.Random(seed).shuffle(idx)
        for i in range(0, len(idx), args.batch):
            chunk = [rows[j] for j in idx[i:i + args.batch]]
            enc = tok([r["passage"] for r in chunk], [r["claim"] for r in chunk], truncation="only_first",
                      max_length=MAX_LEN, padding=True, return_tensors="pt")
            yield enc, torch.tensor([LABEL2ID[r["label"]] for r in chunk])

    def predict(rows: list[dict]) -> list[str]:
        model.eval()
        out = []
        with torch.no_grad():
            for enc, _ in batches(rows, False):
                out += [id2label[i] for i in model(**enc).logits.argmax(-1).tolist()]
        model.train()
        return out

    # Class weights: "partial" is the rarest label and the hardest; unweighted training ignores it.
    counts = Counter(r["label"] for r in sets["train"])
    weights = torch.tensor([len(sets["train"]) / (3 * max(counts[id2label[i]], 1)) for i in range(3)], dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(sets["train"]) + args.batch - 1) // args.batch)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    params = {"base": BASE, "epochs": args.epochs, "lr": args.lr, "batch": args.batch, "max_len": MAX_LEN,
              **{f"n_{k}": len(v) for k, v in sets.items()}, "class_weights": [round(w, 3) for w in weights.tolist()]}
    gold_val = [r["label"] for r in sets["val"]]
    zero_shot = predict(sets["val"])
    report = {"zero_shot_val": {"accuracy": round(float(np.mean([p == g for p, g in zip(zero_shot, gold_val)])), 4),
                                "macro_f1": round(macro_f1(gold_val, zero_shot), 4)}}
    print("zero-shot", report["zero_shot_val"])
    best = -1.0
    t0 = time.time()
    with tracked("m2-verifier", f"deberta-xsmall-e{args.epochs}", params):
        model.train()
        step = 0
        for epoch in range(args.epochs):
            for enc, y in batches(sets["train"], True, seed=epoch):
                loss = loss_fn(model(**enc).logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    print(f"step {step}/{steps} loss {loss.item():.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            pred = predict(sets["val"])
            acc = float(np.mean([p == g for p, g in zip(pred, gold_val)]))
            f1 = macro_f1(gold_val, pred)
            log_metrics({"val_accuracy": acc, "val_macro_f1": f1}, step=epoch)
            print(f"epoch {epoch + 1}: val accuracy {acc:.4f} macro-F1 {f1:.4f}", flush=True)
            if f1 > best:
                best = f1
                model.save_pretrained(str(CKPT / "best"))
                tok.save_pretrained(str(CKPT / "best"))
                report["best"] = {"epoch": epoch + 1, "val_accuracy": round(acc, 4), "val_macro_f1": round(f1, 4)}
        report["train_minutes"] = round((time.time() - t0) / 60, 1)
    (HERE / "train_report.json").write_text(json.dumps({**params, **report}, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
