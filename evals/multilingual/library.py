"""
A mixed-language library through the real pooled search (services/library_search.py): does a Hindi document's
passage still win when an English document is searched alongside it, and the other way round?

Two documents built from XQuAD: the English paragraphs of the first half of the articles (indexed with MiniLM, as
any English upload) and the Hindi paragraphs of the second half (detected as Hindi, indexed with multilingual-e5).
Questions: English ones about the English document, Hindi ones about the Hindi document, English ones about the Hindi
document. Recall@1/@5 of the right paragraph from the whole library, and how often the top passage came from the
right document.

    python -m evals.multilingual.library [--n 60]
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

os.environ["INDEX_DIR"] = tempfile.mkdtemp(prefix="ml-library-")
HERE = Path(__file__).parent


def main() -> None:
    from evals.multilingual.run import load
    from services import library_search, multilingual
    from services.ingestion import save_faiss_index

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()

    en, hi = load("en"), load("hi")
    contexts_en = list(dict.fromkeys(en["context"]))
    half = len(contexts_en) // 2
    first = set(contexts_en[:half])
    docs = {}
    for name, df, keep in (("en-doc", en, lambda c, i: en["context"][i] in first),
                           ("hi-doc", hi, lambda c, i: en["context"][i] not in first)):
        paras = list(dict.fromkeys(df["context"][i] for i in range(len(df)) if keep(None, i)))
        embedder, lang = multilingual.embedder_for_text(" ".join(paras))
        vecs = multilingual.passage_vectors(paras, embedder)
        save_faiss_index(name, paras, list(range(1, len(paras) + 1)), vecs, info={"embedder": embedder, "language": lang})
        docs[name] = {"paras": {p: k for k, p in enumerate(paras)}, "embedder": embedder, "language": lang}
        print(name, len(paras), "passages,", lang, embedder, flush=True)

    class Doc:
        def __init__(self, id):
            self.id, self.filename = id, id

    library = [Doc("en-doc"), Doc("hi-doc")]
    sets = {
        "en question -> en doc": [(en["question"][i], "en-doc", en["context"][i]) for i in range(len(en)) if en["context"][i] in first],
        "hi question -> hi doc": [(hi["question"][i], "hi-doc", hi["context"][i]) for i in range(len(hi)) if en["context"][i] not in first],
        "en question -> hi doc": [(en["question"][i], "hi-doc", hi["context"][i]) for i in range(len(en)) if en["context"][i] not in first],
    }
    out = {}
    # control: the same English questions with the English document alone
    sets["en question -> en doc (alone)"] = sets["en question -> en doc"]
    for name, qs in sets.items():
        qs = qs[:: max(1, len(qs) // args.n)][: args.n]
        r1 = r5 = right_doc = 0
        top_scores, t = [], time.perf_counter()
        for q, doc, para in qs:
            got = library_search.search(library[:1] if "alone" in name else library, q, top_k=5)
            ids = [(c["doc_id"], c["chunk_id"]) for c in got]
            gold = (doc, docs[doc]["paras"][para])
            r1 += ids[:1] == [gold]
            r5 += gold in ids
            right_doc += bool(got) and got[0]["doc_id"] == doc
            top_scores.append(float(got[0].get("rerank_score", 0)) if got else 0.0)
        n = len(qs)
        out[name] = {"n": n, "r@1": round(r1 / n, 3), "r@5": round(r5 / n, 3), "top_from_right_doc": round(right_doc / n, 3),
                     "top_score_median": round(sorted(top_scores)[n // 2], 3), "ms_per_q": round(1000 * (time.perf_counter() - t) / n)}
        print(name, out[name], flush=True)
    (HERE / "library.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    import config  # noqa: F401

    main()
