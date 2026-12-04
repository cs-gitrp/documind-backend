"""
Check that services/entities.py (numpy + onnxruntime) reproduces GLiNER.predict_entities (torch).

  python -m training.m4_entities.parity   (training environment)

Runs both on passages from the training corpus: first with the fp32 ONNX export (tests the input
preparation and decoding), then with the int8 model the app ships (measures what quantisation costs).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    from gliner import GLiNER

    from services.entities import LABELS, EntityModel
    from training.corpus import passages

    texts = [p["text"] for p in passages(3, seed=4)]
    ref = GLiNER.from_pretrained(os.getenv("GLINER_BASE", "urchade/gliner_multi-v2.1"))
    want = [{(e["start"], e["end"], e["label"]) for e in ref.predict_entities(t, list(LABELS), threshold=0.5)} for t in texts]
    report = {}
    for name in ("model-fp32.onnx", "model.onnx"):
        tmp = HERE / "model"
        m = EntityModel.__new__(EntityModel)
        EntityModel.__init__(m, tmp) if name == "model.onnx" else None
        if name != "model.onnx":
            import onnxruntime as ort

            EntityModel.__init__(m, tmp)
            m.session = ort.InferenceSession(str(tmp / name), providers=["CPUExecutionProvider"])
        got = [{(e.start, e.end, e.label) for e in m.extract(t, specific_only=False)} for t in texts]
        same = sum(a == b for a, b in zip(want, got))
        tp = sum(len(a & b) for a, b in zip(want, got))
        report[name] = {"texts": len(texts), "identical": same, "entities_torch": sum(map(len, want)),
                        "entities_onnx": sum(map(len, got)), "overlap": tp}
        for t, a, b in zip(texts, want, got):
            if a != b:
                print(name, "DIFF", sorted(a - b)[:3], sorted(b - a)[:3], "|", t[:80])
                break
    print(json.dumps(report, indent=1))
    (HERE / "parity.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
