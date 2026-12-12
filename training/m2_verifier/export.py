"""
Export an NLI cross-encoder (the base, or our fine-tuned M2) to ONNX for services/verifier.py.

  python -m training.m2_verifier.export --model cross-encoder/nli-deberta-v3-xsmall --out training/m2_verifier/base
  python -m training.m2_verifier.export --model training/m2_verifier/.checkpoints/best --out training/m2_verifier/model

Writes model.onnx, tokenizer.json and verifier.json (which output index means yes / partial / no).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# NLI checkpoints say entailment / neutral / contradiction; the app says yes / partial / no.
NLI_TO_APP = {"entailment": "yes", "neutral": "partial", "contradiction": "no"}


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cross-encoder/nli-deberta-v3-xsmall")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=384)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    tok.save_pretrained(str(out / "tok"))
    (out / "tok" / "tokenizer.json").replace(out / "tokenizer.json")
    enc = tok(["Revenue was 48.2 million dollars."], ["Revenue was 48 million."], return_tensors="pt")
    names = [n for n in ("input_ids", "attention_mask", "token_type_ids") if n in enc]
    with torch.no_grad():
        torch.onnx.export(model, tuple(enc[n] for n in names), str(out / "model.onnx"), input_names=names,
                          output_names=["logits"], dynamic_axes={**{n: {0: "b", 1: "t"} for n in names}, "logits": {0: "b"}},
                          opset_version=17, dynamo=False)
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    labels = [NLI_TO_APP.get(id2label[i], id2label[i]) for i in range(len(id2label))]
    path = Path(__file__).with_name("train_report.json")             # `yes_at`: from which confidence the app trusts a "yes"
    trained = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    (out / "verifier.json").write_text(json.dumps({"labels": labels, "max_len": args.max_len, "yes_at": trained.get("yes_at"),
                                                   "base": trained.get("base", args.model), "inputs": names}, indent=1), encoding="utf-8")
    print("labels", labels, "inputs", names, "size MB", round((out / "model.onnx").stat().st_size / 1e6))


if __name__ == "__main__":
    main()
