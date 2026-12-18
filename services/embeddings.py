"""
all-MiniLM-L6-v2 sentence embeddings on ONNX Runtime, no PyTorch.

The model is the official ONNX export from the sentence-transformers repo, and the
pipeline matches SentenceTransformer("all-MiniLM-L6-v2") exactly: lowercase
WordPiece, truncation at 256 tokens, mean pooling over real tokens, L2 normalise.
Existing FAISS indexes stay valid (tests/test_embeddings.py checks parity).

Why: torch + sentence-transformers cost ~435 MB of RAM and ~1.5 GB of disk just to
run this one small model, which doesn't fit a 1 GB free-tier VM. onnxruntime is
already loaded for the FlashRank reranker, so this adds only the model itself.
"""

from __future__ import annotations

import os
import threading

import numpy as np

REPO = "sentence-transformers/all-MiniLM-L6-v2"
# EMBED_MODEL: another embedder with the same layout (tokenizer.json, onnx/model.onnx): a Hub repo or a local folder,
# e.g. M3 (training/m3_retrieval). Indexes built with one embedder don't match another (see model_id()).


def model_id() -> str:
    return os.getenv("EMBED_MODEL", REPO)


def _file(name: str) -> str:
    from huggingface_hub import hf_hub_download

    model = model_id()
    return os.path.join(model, name) if os.path.isdir(model) else hf_hub_download(model, name)
MAX_TOKENS = 256          # SentenceTransformer's max_seq_length for this model
BATCH = 32


class MiniLM:
    def __init__(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(_file("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        from services.cpu import cpu_budget

        # Size the pool to the cores we may actually use (containers report the host's count).
        opts.intra_op_num_threads = int(os.getenv("EMBED_THREADS") or cpu_budget())
        opts.inter_op_num_threads = 1
        # The CPU memory arena keeps peak buffers forever: ingesting a 32-page PDF grew the
        # process by ~330 MB with it, ~10 MB without, at no measurable speed cost.
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(_file("onnx/model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def encode(self, texts: list[str], batch_size: int = BATCH, **_ignored) -> np.ndarray:
        """Same contract as SentenceTransformer.encode: (n, 384) float32, unit length."""
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[i:i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feed)[0]                      # (batch, tokens, 384)
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            out.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 384), dtype=np.float32)


_model: MiniLM | None = None
_lock = threading.Lock()


def get_model() -> MiniLM:
    global _model
    with _lock:
        if _model is None:
            _model = MiniLM()
    return _model


# ── Multilingual documents (TRD §6 S4+) ────────────────────────────────────────────────────────────────────────
# A document that isn't English is indexed with a multilingual model instead (services/multilingual.py decides),
# so English documents keep the exact embeddings every benchmark measured. multilingual-e5-small: 100 languages,
# one vector space across them (an English question finds a Hindi passage), int8 ONNX ~118 MB, loaded only once
# such a document exists. e5 wants "query: " and "passage: " in front of the text.

MULTI_REPO = "intfloat/multilingual-e5-small"
MULTI_FILE = "onnx/model_qint8_avx512_vnni.onnx"
MULTI_NAME = "multilingual-e5-small"
MULTI_MAX_TOKENS = 512


class E5:
    def __init__(self, repo: str = MULTI_REPO, file: str = MULTI_FILE, max_tokens: int = MULTI_MAX_TOKENS) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        from services.cpu import cpu_budget

        self.tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_tokens)
        pad = self.tokenizer.token_to_id("<pad>")
        self.tokenizer.enable_padding(pad_id=pad if pad is not None else 0, pad_token="<pad>" if pad is not None else "[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("EMBED_THREADS") or cpu_budget())
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(hf_hub_download(repo, file), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def _encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[i:i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self.session.run(None, feed)[0]
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            out.append(pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None))
        return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 384), dtype=np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts])

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"query: {t}" for t in texts])


_multi: E5 | None = None


def get_multilingual() -> E5:
    global _multi
    with _lock:
        if _multi is None:
            _multi = E5()
    return _multi
