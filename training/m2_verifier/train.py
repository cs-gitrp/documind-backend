"""
Train M2: fine-tune an NLI cross-encoder on (passage, claim) -> yes / partial / no.

  python -m training.m2_verifier.train [--base ...]      (a free Kaggle GPU: ~25 min for xsmall, ~55 min for base)

Data: data/pairs.jsonl, labelled by the app's LLM verifier (training/m2_verifier/generate.py; the labels were redone on
11 Dec 2026, when the app's check of the verifier's quotes turned out to reject true ones), plus augment.py's sentences.
Splits are by passage, so no passage is in two of them:
  train + val  80%: five-fold cross-validation with whole documents held out chooses the base model and the confidence
               from which "yes" is trusted; the model that ships is then trained on all of it
  test         20%, data/human_test.jsonl (72 of its pairs, labelled by hand) and data/held.jsonl.gz: only ever scored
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


NLI = {"contradiction": "no", "entailment": "yes", "neutral": "partial"}
NAMES = ["no", "yes", "partial"]
FOLDS, EPOCHS, EXTRA = 5, 2, 1500       # EXTRA: augmented pairs mixed in with the labelled ones (each of those twice)
YES_PRECISION = 0.95                     # "yes" is trusted from the lowest confidence where it is right this often


def yes_threshold(probs, gold: list[str]) -> tuple[float, int, int]:
    """(confidence, right, total): the lowest from which out-of-fold "yes" verdicts are right YES_PRECISION of the time."""
    top = [max(p) for p in probs]
    said = [NAMES[max(range(3), key=lambda k: p[k])] for p in probs]
    for t in (x / 200 for x in range(100, 200)):
        hit = [g for g, s, c in zip(gold, said, top) if s == "yes" and c >= t]
        if len(hit) >= 20 and sum(g == "yes" for g in hit) / len(hit) >= YES_PRECISION:
            return t, sum(g == "yes" for g in hit), len(hit)
    return 1.01, 0, 0                    # never


def main() -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    from training.m2_verifier.augment import load_extra

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--lr", type=float, default=3e-5, help="3e-5 for xsmall, 1.5e-5 for base")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = split()
    labelled, extra = sets["train"] + sets["val"], load_extra("augmented")
    docs = sorted({r["doc"] for r in labelled} | {r["doc"] for r in extra})
    random.Random(1).shuffle(docs)
    fold = {d: i % FOLDS for i, d in enumerate(docs)}
    flat = lambda s: " ".join(s.split())  # noqa: E731

    def fit(rows: list[dict], seed: int):
        torch.manual_seed(seed)
        tok = AutoTokenizer.from_pretrained(args.base)
        model = AutoModelForSequenceClassification.from_pretrained(args.base).to(device).float()
        order = {NLI[v.lower()]: int(k) for k, v in model.config.id2label.items()}

        def batch(b):
            enc = tok([flat(r["passage"]) for r in b], [flat(r["claim"]) for r in b], truncation="only_first",
                      max_length=MAX_LEN, padding=True, return_tensors="pt")
            return enc, torch.tensor([order[r["label"]] for r in b])

        def predict(rows: list[dict]) -> list[list[float]]:
            model.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(rows), 32):
                    enc, _ = batch(rows[i:i + 32])
                    p = torch.softmax(model(**{k: v.to(device) for k, v in enc.items()}).logits.float(), -1).cpu()
                    out += p[:, [order[n] for n in NAMES]].tolist()
            model.train()
            return out

        counts = Counter(r["label"] for r in rows)
        weights = torch.ones(3, device=device)
        for n in NAMES:                  # "partial" is rare; unweighted training ignores it
            weights[order[n]] = min(3.0, len(rows) / (3 * max(counts[n], 1)))
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        data = DataLoader(rows, batch_size=16, shuffle=True, collate_fn=batch, generator=torch.Generator().manual_seed(seed))
        plain = ("bias", "LayerNorm.weight")
        opt = torch.optim.AdamW([{"params": [p for n, p in model.named_parameters() if not any(x in n for x in plain)], "weight_decay": 0.01},
                                 {"params": [p for n, p in model.named_parameters() if any(x in n for x in plain)], "weight_decay": 0}], lr=args.lr)
        steps = EPOCHS * len(data)
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        model.train()
        for _ in range(EPOCHS):
            for enc, y in data:
                loss = loss_fn(model(**{k: v.to(device) for k, v in enc.items()}).logits.float(), y.to(device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        return model, tok, predict

    def mix(rows: list[dict], more: list[dict], seed: int) -> list[dict]:
        return rows * 2 + random.Random(seed).sample(more, min(EXTRA, len(more)))

    params = {"base": args.base, "epochs": EPOCHS, "lr": args.lr, "max_len": MAX_LEN, "labelled": len(labelled), "augmented": len(extra)}
    t0 = time.time()
    with tracked("m2-verifier", args.base.split("/")[-1], params):
        oof: list = [None] * len(labelled)
        for f in range(FOLDS):
            _, _, predict = fit(mix([r for r in labelled if fold[r["doc"]] != f], [r for r in extra if fold[r["doc"]] != f], f), f)
            here = [i for i, r in enumerate(labelled) if fold[r["doc"]] == f]
            for i, p in zip(here, predict([labelled[i] for i in here])):
                oof[i] = p
        gold = [r["label"] for r in labelled]
        pred = [NAMES[max(range(3), key=lambda k: p[k])] for p in oof]
        at, right, total = yes_threshold(oof, gold)
        report = {"cv_accuracy": round(sum(a == b for a, b in zip(gold, pred)) / len(gold), 4), "cv_macro_f1": round(macro_f1(gold, pred), 4),
                  "yes_at": at, "cv_yes_right": right, "cv_yes_total": total}
        model, tok, _ = fit(mix(labelled, extra, 0), 0)
        model.save_pretrained(str(CKPT / "best"))
        tok.save_pretrained(str(CKPT / "best"))
        report["train_minutes"] = round((time.time() - t0) / 60, 1)
        log_metrics({"cv_accuracy": report["cv_accuracy"], "yes_at": at}, step=0)
    (HERE / "train_report.json").write_text(json.dumps({**params, **report}, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
