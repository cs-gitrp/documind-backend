"""
Multilingual documents: which embedder and reranker find the right passage in a document that isn't English?

XQuAD (google/xquad): the same 240 Wikipedia paragraphs and 1,190 questions, professionally translated into 11
languages. For each language, the 240 paragraphs are one document's passages (each is about one of our chunks), and
a sample of questions asks for them:
  * same-language: a question in the document's language;
  * cross-lingual: the English version of the same question (someone who reads English asking about, say, a Hindi
    contract).
English is run too, as the control: the current pipeline must not get worse there.

Stages, as in services/retrieval.py: dense top-20 (cosine), BM25 top-20, RRF fusion, then a reranker on the fused
top-20 (one pair at a time, as in production). Recall@1/@5 and MRR@10 of the paragraph each question came from.

    python -m evals.multilingual.run [--n 100] [--langs hi,es,de,ar,zh,ru] [--rerank]
Results: evals/multilingual/results.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CAND = 20
RERANK_CAND = 10     # candidates the reranker scores in this eval (production: 20); keeps a run to minutes


def load(lang: str):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    return pd.read_parquet(hf_hub_download("google/xquad", f"xquad.{lang}/validation-00000-of-00001.parquet", repo_type="dataset"))


def bm25_top(corpus: list[str], queries: list[str], k: int) -> list[list[int]]:
    from rank_bm25 import BM25Okapi

    bm = BM25Okapi([c.lower().split() for c in corpus])
    return [list(np.argsort(bm.get_scores(q.lower().split()))[::-1][:k]) for q in queries]


def dense_top(pv: np.ndarray, qv: np.ndarray, k: int) -> list[list[int]]:
    return [list(np.argsort(-(pv @ q))[:k]) for q in qv]


def rrf(a: list[int], b: list[int], k: int = 60) -> list[int]:
    s: dict[int, float] = {}
    for lst in (a, b):
        for r, i in enumerate(lst):
            s[i] = s.get(i, 0) + 1 / (k + r + 1)
    return sorted(s, key=lambda i: -s[i])


def metrics(ranked: list[list[int]], gold: list[int]) -> dict:
    r1 = np.mean([g in r[:1] for r, g in zip(ranked, gold)])
    r5 = np.mean([g in r[:5] for r, g in zip(ranked, gold)])
    mrr = np.mean([1 / (r[:10].index(g) + 1) if g in r[:10] else 0 for r, g in zip(ranked, gold)])
    return {"r@1": round(float(r1), 3), "r@5": round(float(r5), 3), "mrr@10": round(float(mrr), 3)}


class Rerankers:
    def __init__(self, which: str = "en,multi"):
        from flashrank import Ranker

        cache = os.path.join(os.getenv("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface")), "flashrank")
        self.models = {"en": Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=cache)}
        if "multi" in which:
            self.models["multi"] = Ranker(model_name="ms-marco-MultiBERT-L-12", cache_dir=cache)

    def rank(self, which: str, query: str, corpus: list[str], cand: list[int]) -> tuple[list[int], list[float]]:
        from flashrank import RerankRequest

        out = []
        for i in cand:
            out += self.models[which].rerank(RerankRequest(query=query, passages=[{"id": int(i), "text": corpus[i]}]))
        out.sort(key=lambda r: -r["score"])
        return [r["id"] for r in out], [float(r["score"]) for r in out]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--langs", default="en,hi,es,de,ar,zh,ru")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--rerankers", default="en,multi", help="which rerankers to compare (multi: ms-marco-MultiBERT-L-12)")
    args = ap.parse_args()

    from services.embeddings import get_model, get_multilingual

    minilm, e5 = get_model(), get_multilingual()
    rr = Rerankers(args.rerankers) if args.rerank else None
    en = load("en")
    rng = np.random.default_rng(7)
    pick = sorted(rng.choice(len(en), size=min(args.n, len(en)), replace=False))
    out: dict = {"n": len(pick), "candidates": CAND, "langs": {}}

    for lang in args.langs.split(","):
        df = load(lang)
        corpus = list(dict.fromkeys(df["context"]))
        cidx = {c: i for i, c in enumerate(corpus)}
        gold = [cidx[df["context"][i]] for i in pick]
        sets = {"same": [df["question"][i] for i in pick]}
        if lang != "en":
            sets["cross"] = [en["question"][i] for i in pick]
        t = time.perf_counter()
        pv = {"minilm": minilm.encode(corpus), "e5": e5.encode_passages(corpus)}
        res: dict = {"passages": len(corpus), "embed_s": round(time.perf_counter() - t, 1)}
        for name, qs in sets.items():
            qv = {"minilm": minilm.encode(qs), "e5": e5.encode_queries(qs)}
            bm = bm25_top(corpus, qs, CAND)
            row: dict = {"bm25": metrics(bm, gold)}
            for m in ("minilm", "e5"):
                dense = dense_top(pv[m], qv[m], CAND)
                fused = [rrf(d, b)[:CAND] for d, b in zip(dense, bm)]
                row[f"{m}.dense"] = metrics(dense, gold)
                row[f"{m}.hybrid"] = metrics(fused, gold)
                if rr and (m == "e5" or lang == "en"):
                    base = dense if m == "e5" else fused          # e5: dense only (BM25 hurt, above); MiniLM: production
                    for which in args.rerankers.split(","):
                        t = time.perf_counter()
                        ranked, top_scores, gold_scores = [], [], []
                        for q, c, g in zip(qs, base, gold):
                            ids, sc = rr.rank(which, q, corpus, c[:RERANK_CAND])
                            ranked.append(ids)
                            top_scores.append(sc[0])
                            if g in ids:
                                gold_scores.append(sc[ids.index(g)])
                        row[f"{m}.{'dense' if m == 'e5' else 'hybrid'}+rerank_{which}"] = {
                            **metrics(ranked, gold), "ms_per_q": round(1000 * (time.perf_counter() - t) / len(qs)),
                            "gold_score_p10": round(float(np.percentile(gold_scores, 10)), 3) if gold_scores else None,
                            "gold_score_median": round(float(np.median(gold_scores)), 3) if gold_scores else None,
                        }
            res[name] = row
            print(lang, name, json.dumps(row), flush=True)
        out["langs"][lang] = res
        (HERE / ("results_rerank.json" if rr else "results.json")).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import config  # noqa: F401

    main()
