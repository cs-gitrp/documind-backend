"""The image safety check (services/image_safety.py): verdicts come from the classifier's labels, and it fails closed.
The real ONNX model is only fetched with DOCUMIND_NETWORK_TESTS=1."""

import os

import numpy as np
import pytest
from PIL import Image

from services import image_safety


class _Session:
    def __init__(self, logits):
        self.logits = np.asarray([logits], dtype=np.float32)

    def get_inputs(self):
        return [type("I", (), {"name": "pixel_values"})()]

    def run(self, _, feed):
        assert feed["pixel_values"].shape == (1, 3, 224, 224)
        return [self.logits]


def _fake(monkeypatch, logits, labels=None):
    prep = {"size": {"height": 224, "width": 224}, "rescale_factor": 1 / 255, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}
    monkeypatch.setattr(image_safety, "_model", (_Session(logits), labels or {0: "normal", 1: "nsfw"}, prep))


def test_the_nsfw_label_decides_whatever_its_index(monkeypatch):
    img = Image.new("RGB", (1024, 576), (90, 90, 90))
    _fake(monkeypatch, [3.0, -3.0])
    assert image_safety.is_safe(img) and image_safety.nsfw_score(img) < 0.01
    _fake(monkeypatch, [-3.0, 3.0])
    assert not image_safety.is_safe(img)
    _fake(monkeypatch, [3.0, -3.0], {0: "nsfw", 1: "normal"})          # the label, not the position, is what counts
    assert not image_safety.is_safe(img)


def test_a_check_that_cant_run_raises_so_nothing_is_shown(monkeypatch):
    monkeypatch.setattr(image_safety, "_model", None)

    def no_model():
        raise OSError("can't download the classifier")

    monkeypatch.setattr(image_safety, "_load", no_model)
    with pytest.raises(OSError):
        image_safety.is_safe(Image.new("RGB", (64, 64)))


@pytest.mark.skipif(os.getenv("DOCUMIND_NETWORK_TESTS") != "1", reason="downloads the classifier")
def test_the_real_classifier_passes_a_plain_picture():
    monkey = image_safety._model
    image_safety._model = None
    try:
        assert image_safety.is_safe(Image.new("RGB", (1024, 576), (240, 235, 225)))
    finally:
        image_safety._model = monkey
