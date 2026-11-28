"""FAISS pads results with -1 when top_k exceeds the index size; those must be dropped."""

from types import SimpleNamespace as NS

import faiss
import numpy as np

import services.retrieval as retrieval


def test_dense_retrieve_ignores_faiss_padding(monkeypatch):
    dim = 4
    index = faiss.IndexFlatL2(dim)
    index.add(np.ones((1, dim), dtype=np.float32))          # one chunk only
    meta = {"chunks": ["only chunk"], "pages": [1]}
    fake_model = NS(encode=lambda texts: np.ones((len(texts), dim), dtype=np.float32))
    monkeypatch.setattr(retrieval, "get_model", lambda: fake_model)

    results = retrieval._dense_retrieve(index, meta, "query", top_k=5)

    assert [r["chunk_id"] for r in results] == [0]
