"""
Train M3: fine-tune sentence-transformers/all-MiniLM-L6-v2 on (question, passage, hard negative) triplets with
MultipleNegativesRankingLoss (in-batch negatives + one BM25 hard negative each), then export ONNX in the same
form as the official export the app loads (services/embeddings.py): inputs input_ids / attention_mask /
token_type_ids, output last_hidden_state; mean pooling and L2 normalisation stay in the app.

Runs on a Kaggle T4 (kaggle/run_m3.py pushes data + this file); also runs on a CPU, slowly.

  python -m training.m3_retrieval.train --data training/m3_retrieval/data --out training/m3_retrieval/model

Metric: recall@5 and MRR@10 for the held-out documents' questions, searching every chunk of those documents
(training/m3_retrieval/generate.py), for the base model and the fine-tuned one. Written to results.json.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

BASE = "sentence-transformers/all-MiniLM-L6-v2"


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def retrieval_scores(model, val: list[dict], corpus: list[dict], k: int = 5) -> dict:
    """recall@k and MRR@10 for each question, searching all chunks of its document (as the app does per doc)."""
    import numpy as np

    by_doc: dict[str, list[dict]] = {}
    for c in corpus:
        by_doc.setdefault(c["doc"], []).append(c)
    hits, rr = [], []
    for doc, chunks in by_doc.items():
        qs = [v for v in val if v["doc"] == doc]
        if not qs:
            continue
        emb = model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        qe = model.encode([q["query"] for q in qs], batch_size=64, normalize_embeddings=True, convert_to_numpy=True)
        order = np.argsort(-(qe @ emb.T), axis=1)
        ids = [c["id"] for c in chunks]
        for q, row in zip(qs, order, strict=True):
            ranked = [ids[i] for i in row[:10]]
            pos = ranked.index(q["positive_id"]) + 1 if q["positive_id"] in ranked else None
            hits.append(pos is not None and pos <= k)
            rr.append(1 / pos if pos else 0.0)
    return {f"recall@{k}": round(sum(hits) / len(hits), 4), "mrr@10": round(sum(rr) / len(rr), 4), "questions": len(hits)}


def export_onnx(model_dir: Path, out: Path) -> None:
    """ONNX with the official export's names, so services/embeddings.py can load it unchanged."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModel.from_pretrained(model_dir).eval()
    enc = tok(["an example sentence", "and a second, longer example sentence"], padding=True, return_tensors="pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        m, (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]), str(out),
        input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["last_hidden_state"],
        dynamic_axes={n: {0: "batch", 1: "sequence"} for n in ("input_ids", "attention_mask", "token_type_ids", "last_hidden_state")},
        opset_version=17, do_constant_folding=True, dynamo=False,   # the classic exporter: no onnxscript needed
    )


def onnx_parity(model_dir: Path, onnx_path: Path, texts: list[str]) -> float:
    """Largest |cosine difference| between the PyTorch model and the ONNX export, app-style pooling."""
    import numpy as np
    import onnxruntime as ort
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    st = SentenceTransformer(str(model_dir), device="cpu")
    a = st.encode(texts, normalize_embeddings=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="np")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    h = sess.run(None, {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask", "token_type_ids")})[0]
    mask = enc["attention_mask"][..., None]
    b = (h * mask).sum(1) / mask.sum(1)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float(np.max(np.abs((a * b).sum(1) - 1.0)))


def main() -> None:
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, losses
    from sentence_transformers.trainer import SentenceTransformerTrainer
    from sentence_transformers.training_args import (
        BatchSamplers,
        SentenceTransformerTrainingArguments,
    )

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parent / "data"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "model"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    random.seed(0)

    train = read(data / "train.jsonl")
    val, corpus = read(data / "val.jsonl"), read(data / "val_corpus.jsonl")
    random.shuffle(train)
    model = SentenceTransformer(BASE)
    model.max_seq_length = 256                                  # as the app truncates
    t0 = time.time()
    before = retrieval_scores(model, val, corpus)
    print("base:", before, flush=True)

    ds = Dataset.from_list([{"anchor": r["query"], "positive": r["positive"], "negative": r["negative"]} for r in train])
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(out.parent / ".checkpoints"), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch,
        learning_rate=args.lr, warmup_ratio=0.1, fp16=True, batch_sampler=BatchSamplers.NO_DUPLICATES,
        save_strategy="no", logging_steps=20, report_to=[], seed=0,
    )
    SentenceTransformerTrainer(model=model, args=targs, train_dataset=ds,
                               loss=losses.MultipleNegativesRankingLoss(model)).train()
    after = retrieval_scores(model, val, corpus)
    print("fine-tuned:", after, flush=True)

    model.save(str(out))
    onnx_path = out / "onnx" / "model.onnx"
    export_onnx(out, onnx_path)
    drift = onnx_parity(out, onnx_path, [r["query"] for r in train[:32]] + [c["text"] for c in corpus[:32]])
    results = {"base_model": BASE, "train_pairs": len(train), "val_questions": len(val), "val_chunks": len(corpus),
               "epochs": args.epochs, "batch": args.batch, "lr": args.lr, "base": before, "fine_tuned": after,
               "onnx_max_cosine_drift": drift, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
