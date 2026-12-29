"""
The safety check every generated image passes before anyone sees it: Falconsai/nsfw_image_detection (Apache-2.0, a ViT
classifier), run as ONNX on the CPU, so it needs no torch and no GPU (the CPU-only server has neither).

The ONNX file is onnx-community's conversion of that same model, pinned to a revision. Checked 29 Dec 2026 against the
original PyTorch model on 31 safe pictures (screenshots, photos-like noise, gradients, flat colours, several sizes): the
NSFW probability matched to 6 decimals and every verdict agreed. It fails closed: if the classifier can't load or run, the caller gets
an error and the image is not shown.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading

logger = logging.getLogger(__name__)

REPO = os.getenv("IMAGE_SAFETY_ONNX", "onnx-community/nsfw_image_detection-ONNX")
REVISION = os.getenv("IMAGE_SAFETY_REVISION", "1ceb3c7fe1e9f3f2507e6df577437f23a9149fd5")
FILE = "onnx/model.onnx"                 # full precision: the quantised files trade accuracy for size
THRESHOLD = 0.5
_lock = threading.Lock()
_model: tuple | None = None


def _load():
    global _model
    with _lock:
        if _model is None:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, FILE, revision=REVISION)
            labels = json.load(open(hf_hub_download(REPO, "config.json", revision=REVISION)))["id2label"]
            prep = json.load(open(hf_hub_download(REPO, "preprocessor_config.json", revision=REVISION)))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
            _model = (session, {int(k): v.lower() for k, v in labels.items()}, prep)
    return _model


def _pixels(image, prep: dict):
    import numpy as np

    size = prep.get("size", {"height": 224, "width": 224})
    w, h = (size.get("width", 224), size.get("height", 224)) if isinstance(size, dict) else (size, size)
    from PIL import Image

    img = image.convert("RGB").resize((w, h), int(prep.get("resample", Image.BILINEAR)))
    x = np.asarray(img, dtype=np.float32) * float(prep.get("rescale_factor", 1 / 255))
    mean = np.asarray(prep.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
    std = np.asarray(prep.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32)
    return ((x - mean) / std).transpose(2, 0, 1)[None]


def nsfw_score(image) -> float:
    """The probability that the image is NSFW (0..1). A PIL image or encoded bytes. Raises if the check can't run."""
    import numpy as np
    from PIL import Image

    if isinstance(image, (bytes, bytearray)):
        image = Image.open(io.BytesIO(image))
    session, labels, prep = _load()
    logits = session.run(None, {session.get_inputs()[0].name: _pixels(image, prep)})[0][0]
    p = np.exp(logits - logits.max())
    p /= p.sum()
    nsfw = next(i for i, name in labels.items() if name == "nsfw")
    return float(p[nsfw])


def is_safe(image) -> bool:
    return nsfw_score(image) <= THRESHOLD
