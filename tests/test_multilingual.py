"""Documents in other languages (services/multilingual.py): detection, the per-document embedder, dense-only search."""

import json
import os
import uuid

import numpy as np
import pytest

from config import INDEX_DIR
from services import embeddings, multilingual, retrieval
from services.ingestion import index_text_only

HINDI = ("भारत का संविधान 26 जनवरी 1950 को लागू हुआ। इसमें नागरिकों के मौलिक अधिकार और कर्तव्य बताए गए हैं। "
         "संसद कानून बनाती है और सर्वोच्च न्यायालय उनकी व्याख्या करता है।")
SPANISH = ("El contrato entra en vigor el primero de enero y tiene una duración de dos años. El arrendatario debe pagar "
           "la renta antes del día cinco de cada mes, y los gastos de mantenimiento corren por cuenta del propietario.")
ENGLISH = ("The lease starts on the first of January and runs for two years. The tenant pays rent before the fifth of "
           "each month, and the landlord covers maintenance.")


@pytest.mark.parametrize("text,lang", [
    (ENGLISH, "en"), (HINDI, "hi"), (SPANISH, "es"),
    ("Der Vertrag tritt am ersten Januar in Kraft und hat eine Laufzeit von zwei Jahren. Die Miete ist bis zum fünften "
     "eines jeden Monats zu zahlen, und die Instandhaltung übernimmt der Vermieter.", "de"),
    ("合同自一月一日起生效，期限为两年。租户须在每月五日前支付租金。", "zh"),
    ("契約は一月一日に発効し、期間は二年間です。賃借人は毎月五日までに家賃を支払います。", "ja"),
    ("يبدأ العقد في الأول من يناير ومدته سنتان، ويدفع المستأجر الإيجار قبل الخامس من كل شهر.", "ar"),
    ("Договор вступает в силу первого января и действует два года.", "ru"),
])
def test_detects_the_main_language(text, lang):
    assert multilingual.detect(text) == lang


def test_an_english_document_quoting_another_language_stays_english():
    assert multilingual.detect(ENGLISH * 5 + " The motto reads सत्यमेव जयते.") == "en"
    assert multilingual.detect("Invoice 2041 · 12,400 INR · GST 18% · Due 05/01") == "en"    # names and numbers
    assert multilingual.detect("") == "und"


def test_the_feature_switch_keeps_every_document_on_minilm(monkeypatch):
    from services import features

    monkeypatch.setattr(features, "enabled", lambda name: name != "multilingual_docs")
    assert multilingual.embedder_for_text(HINDI) == (multilingual.MINILM, "hi")


class FakeE5:
    """Same contract as embeddings.E5 with no download: a bag of characters, so similar text has similar vectors."""

    def __init__(self):
        self.queries, self.passages = [], []

    def _vec(self, texts):
        out = np.zeros((len(texts), 384), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t:
                out[i, ord(ch) % 384] += 1
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-9, None)

    def encode_passages(self, texts):
        self.passages += texts
        return self._vec(texts)

    def encode_queries(self, texts):
        self.queries += texts
        return self._vec(texts)


@pytest.fixture
def e5(monkeypatch):
    fake = FakeE5()
    monkeypatch.setattr(embeddings, "get_multilingual", lambda: fake)
    return fake


def _meta(doc_id):
    with open(os.path.join(INDEX_DIR, f"{doc_id}_meta.json"), encoding="utf-8") as f:
        return json.load(f)


def test_a_hindi_document_is_indexed_and_searched_with_the_multilingual_model(e5):
    doc = str(uuid.uuid4())
    out = index_text_only(doc, [{"page": 1, "text": HINDI}, {"page": 2, "text": HINDI[::-1]}], 200, 20)
    assert out["language"] == "hi"
    meta = _meta(doc)
    assert meta["embedder"] == multilingual.E5 and meta["language"] == "hi"
    assert len(e5.passages) == len(meta["chunks"])

    d = retrieval.retrieve_hybrid(doc, "संविधान कब लागू हुआ?", top_k=2, use_reranker=False, diagnostics=True)
    assert e5.queries == ["संविधान कब लागू हुआ?"]
    assert d["bm25_results"] == [] and d["results"]                 # dense only for a multilingual index


def test_an_english_document_keeps_minilm_and_its_meta_unchanged(e5):
    doc = str(uuid.uuid4())
    out = index_text_only(doc, [{"page": 1, "text": ENGLISH}], 200, 20)
    assert out["language"] == "en"
    assert set(_meta(doc)) == {"chunks", "pages"} and e5.passages == []
    d = retrieval.retrieve_hybrid(doc, "when is rent due?", top_k=2, use_reranker=False, diagnostics=True)
    assert d["bm25_results"] and e5.queries == []


def test_figure_passages_added_later_use_the_documents_embedder(e5):
    from services.page_vision import add_chunks

    doc = str(uuid.uuid4())
    index_text_only(doc, [{"page": 1, "text": HINDI}], 200, 20)
    before = len(e5.passages)
    add_chunks(doc, [{"text": "चार्ट: 2020 से 2024 तक बिक्री बढ़ी", "page": 1, "kind": "figure"}])
    assert e5.passages[before:] == ["चार्ट: 2020 से 2024 तक बिक्री बढ़ी"]
    assert _meta(doc)["embedder"] == multilingual.E5


# ── Relevance without a reranker ──

def test_relevance_rewards_a_passage_that_stands_out_on_the_reranker_scale():
    flat = [0.80] + [0.79] * 19                      # nothing stands out: an unanswerable question
    clear = [0.86] + [0.78] * 19                     # one passage clearly ahead
    assert multilingual.relevance(flat)[0] < 0.2 < 0.95 < multilingual.relevance(clear)[0]
    assert multilingual.relevance([0.9, 0.5]) == [0.5, 0.5]       # too few passages to judge: neutral
    assert multilingual.relevance([]) == []


def test_rerank_keeps_multilingual_scores_and_merges_them_with_reranked_english(monkeypatch):
    scored_en = []

    class FakeRanker:
        def rerank(self, req):
            scored_en.extend(p["text"] for p in req.passages)
            return [{"id": p["id"], "score": 0.6} for p in req.passages]

    monkeypatch.setattr(retrieval, "get_reranker", lambda: FakeRanker())
    cands = [{"chunk_id": 0, "chunk": "english"}, {"chunk_id": 1, "chunk": "हिंदी", "multilingual": True, "rerank_score": 0.9},
             {"chunk_id": 2, "chunk": "हिंदी 2", "multilingual": True, "rerank_score": 0.1}]
    out = retrieval._rerank("q", cands, 3)
    assert scored_en == ["english"]                     # the cross-encoder never sees the Hindi passages
    assert [c["chunk_id"] for c in out] == [1, 0, 2]


def test_a_multilingual_document_gets_calibrated_scores_from_retrieve_hybrid(e5):
    doc = str(uuid.uuid4())
    index_text_only(doc, [{"page": i, "text": f"{HINDI} भाग {i}"} for i in range(1, 8)], 120, 10)
    got = retrieval.retrieve_hybrid(doc, "संविधान", top_k=3)
    assert got and all(c["multilingual"] and 0 <= c["rerank_score"] <= 1 for c in got)
    assert [c["rerank_score"] for c in got] == sorted((c["rerank_score"] for c in got), reverse=True)
