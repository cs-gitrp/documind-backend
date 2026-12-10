"""
Export GLiNER (urchade/gliner_multi-v2.1, Apache-2.0) to ONNX for services/entities.py.

  python -m training.m4_entities.export [--model urchade/gliner_multi-v2.1] [--out training/m4_entities/model]

Writes model.onnx (int8 embeddings, fp32 encoder), tokenizer.json and gliner_config.json. No fine-tuning: M4 is zero-shot
unless its measured precision is too low (TRD §7).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    from gliner import GLiNER

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="urchade/gliner_multi-v2.1")
    ap.add_argument("--out", default=str(HERE / "model"))
    args = ap.parse_args()
    out = Path(args.out)
    model = GLiNER.from_pretrained(args.model)
    paths = model.export_to_onnx(out, onnx_filename="model-fp32.onnx", quantize=False)
    # Only the 250k-word embedding table is quantised. Measured 4 Dec 2026 on 21 passages: Gather-only int8
    # gives identical entities (581 MB instead of 1.16 GB); quantising the encoder's MatMuls (any subset,
    # per-channel or not) returns no entities at all: DeBERTa-v3 activations have outliers that dynamic
    # int8 can't represent. GLiNER's own quantize=True does that and is broken the same way.
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(paths["onnx_path"], str(out / "model.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    paths["quantized_path"] = str(out / "model.onnx")
    print(json.dumps(paths))
    import onnxruntime as ort

    s = ort.InferenceSession(paths["quantized_path"], providers=["CPUExecutionProvider"])
    print("inputs", [(i.name, i.shape) for i in s.get_inputs()], "outputs", [(o.name, o.shape) for o in s.get_outputs()])
    print({k: v for k, v in model.config.to_dict().items() if k in ("max_width", "max_len", "ent_token", "sep_token",
           "words_splitter_type", "subtoken_pooling", "span_mode", "model_name", "class_token_index", "max_types")})


if __name__ == "__main__":
    main()
