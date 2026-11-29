"""
The ONNX embedder must reproduce SentenceTransformer("all-MiniLM-L6-v2"), or every
existing FAISS index would silently degrade. Reference values were recorded from
sentence-transformers 5.5.1 before PyTorch was removed. Skipped when the model isn't
in the local Hugging Face cache (unit tests make no network calls); the CI retrieval
benchmark gate exercises the same embedder end to end.
"""

import numpy as np
import pytest

REFERENCE = {
    "What was the gross margin in Q3?": [-0.004613, 0.003148, -0.072996, 0.05132, -0.023266, 0.001622],
    "GOVERN function of the CSF": [-0.036413, 0.026553, -0.051632, 0.020363, 0.062114, 0.044514],
}


@pytest.fixture(scope="module")
def model(monkeypatch_module):
    from services.embeddings import MiniLM

    try:
        return MiniLM()
    except Exception as e:   # model not cached locally
        pytest.skip(f"MiniLM ONNX model not available offline: {type(e).__name__}")


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    mp.setenv("HF_HUB_OFFLINE", "1")
    yield mp
    mp.undo()


def test_matches_sentence_transformers_reference(model):
    vecs = model.encode(list(REFERENCE))
    for v, ref in zip(vecs, REFERENCE.values()):
        np.testing.assert_allclose(v[:6], ref, atol=2e-6)


def test_output_contract(model):
    v = model.encode(["a", "x" * 5000, "Gross margin improved to 72 percent."])
    assert v.shape == (3, 384) and v.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert model.encode([]).shape == (0, 384)
