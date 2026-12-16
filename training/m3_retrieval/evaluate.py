"""
M3 end to end: the held-out documents' questions through the app's real search (dense + BM25, RRF fusion, FlashRank
rerank: services/retrieval.retrieve_hybrid), with the current embedder and with M3. Dense-only scores come from
train.py; this is what users would get.

    python -m training.m3_retrieval.evaluate --model sentence-transformers/all-MiniLM-L6-v2   (one process per model:
    python -m training.m3_retrieval.evaluate --model training/m3_retrieval/model                the embedder is global)

Indexes are built from val_corpus.jsonl (exactly the chunks generate.py wrote), in a scratch INDEX_DIR per model.
Writes training/m3_retrieval/eval-<name>.json; `--compare` prints both with paired-bootstrap 95% intervals.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def run(model: str, name: str) -> dict:
    os.environ["EMBED_MODEL"] = model
    os.environ["INDEX_DIR"] = tempfile.mkdtemp(prefix=f"m3-eval-{name}-")
    from services.embeddings import get_model
    from services.ingestion import save_faiss_index
    from services.retrieval import retrieve_hybrid

    val, corpus = _read(HERE / "data" / "val.jsonl"), _read(HERE / "data" / "val_corpus.jsonl")
    by_doc: dict[str, list[dict]] = {}
    for c in corpus:
        by_doc.setdefault(c["doc"], []).append(c)
    pos_text = {c["id"]: c["text"] for c in corpus}
    emb = get_model()
    for doc, chunks in by_doc.items():
        save_faiss_index(doc, [c["text"] for c in chunks], [c["page"] for c in chunks], emb.encode([c["text"] for c in chunks]))
    rows = []
    for q in val:
        got = retrieve_hybrid(q["doc"], q["query"], top_k=5)
        texts = [g["chunk"] for g in got]
        rank = texts.index(pos_text[q["positive_id"]]) + 1 if pos_text[q["positive_id"]] in texts else None
        rows.append({"query": q["query"], "doc": q["doc"], "rank": rank})
    hit = [r["rank"] is not None for r in rows]
    out = {"model": model, "questions": len(rows), "recall@5": round(sum(hit) / len(hit), 4),
           "mrr@5": round(sum(1 / r["rank"] for r in rows if r["rank"]) / len(rows), 4), "rows": rows}
    (HERE / f"eval-{name}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(name, {k: v for k, v in out.items() if k != "rows"}, flush=True)
    return out


def compare(a: str = "base", b: str = "m3", n: int = 10000) -> dict:
    """Paired bootstrap over questions: the difference in recall@5 and MRR@5, with a 95% interval."""
    ra, rb = (json.loads((HERE / f"eval-{x}.json").read_text(encoding="utf-8"))["rows"] for x in (a, b))
    hits = lambda r: 1.0 if r["rank"] else 0.0  # noqa: E731
    rr = lambda r: 1 / r["rank"] if r["rank"] else 0.0  # noqa: E731
    rng = random.Random(0)
    out = {}
    for metric, f in (("recall@5", hits), ("mrr@5", rr)):
        diffs = [f(y) - f(x) for x, y in zip(ra, rb, strict=True)]
        boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(n))
        out[metric] = {"base": round(sum(map(f, ra)) / len(ra), 4), "m3": round(sum(map(f, rb)) / len(rb), 4),
                       "diff": round(sum(diffs) / len(diffs), 4), "ci95": [round(boots[int(n * .025)], 4), round(boots[int(n * .975)], 4)]}
    out["per_doc"] = {}
    for doc in sorted({r["doc"] for r in ra}):
        sa = [hits(r) for r in ra if r["doc"] == doc]
        sb = [hits(r) for r in rb if r["doc"] == doc]
        out["per_doc"][doc] = {"base": round(sum(sa) / len(sa), 3), "m3": round(sum(sb) / len(sb), 3), "questions": len(sa)}
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--name")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.compare:
        compare()
    else:
        run(args.model, args.name or ("m3" if os.path.isdir(args.model or "") else "base"))
    sys.exit(0)
