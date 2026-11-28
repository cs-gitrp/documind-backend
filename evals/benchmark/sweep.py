"""
Sensitivity sweeps for the retrieval pipeline (no LLM needed):

  * chunk size  — 512 / 1024 / 1536 characters (overlap scales at 12.5%)
  * rerank pool — how many fused candidates the cross-encoder re-scores
                  (top_k × 2 / 4 / 8 → 10 / 20 / 40)

    python -m evals.benchmark.sweep --write

These are sensitivity analyses on the same 48 questions as the main ablation,
not a tuning set: with no held-out split, a setting that only wins here by a
hair would be overfitting. Prefer changes that keep quality while cutting cost.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from evals.benchmark import run as bench  # sets INDEX_DIR before services import
from evals.benchmark.corpus_utils import paired_bootstrap

CHUNK_SIZES = [512, 1024, 1536]
POOL_FACTORS = [2, 4, 8]


def _use_index_dir(path) -> None:
    import services.ingestion as ingestion
    import services.retrieval as retrieval

    path.mkdir(parents=True, exist_ok=True)
    ingestion.INDEX_DIR = str(path)
    retrieval.INDEX_DIR = str(path)


def _build(path, size: int, overlap: int) -> None:
    from services.ingestion import run_ingestion

    _use_index_dir(path)
    stamp = path / "params.json"
    want = {"chunk_size": size, "chunk_overlap": overlap}
    if stamp.exists() and json.loads(stamp.read_text()) == want:
        return
    for doc in sorted(bench.CORPUS_DIR.iterdir()):
        if doc.suffix.lower() in bench.DOC_TYPES:
            run_ingestion(str(doc), bench.DOC_TYPES[doc.suffix.lower()], bench.doc_id(doc.name), size, overlap)
    stamp.write_text(json.dumps(want))


def _measure(questions: list[dict], rerank: bool, factor: int) -> dict:
    from services.retrieval import retrieve_hybrid

    rows, lat = [], []
    for q in questions:
        t = time.perf_counter()
        res = retrieve_hybrid(bench.doc_id(q["doc"]), q["question"], bench.TOP_K, overretrieve_factor=factor, use_reranker=rerank)
        lat.append((time.perf_counter() - t) * 1000)
        rows.append(bench.score(q, res))
    out = {m: round(statistics.mean(r[m] for r in rows), 4) for m in ("hit@1", "hit@5", "mrr@5", "recall@5")}
    out["_rows"] = rows
    mh = [r for r, q in zip(rows, questions) if q["type"] == "multi_hop"]
    out["multi_hop_recall@5"] = round(statistics.mean(r["recall@5"] for r in mh), 4) if mh else None
    out["latency_ms_p50"] = round(statistics.median(lat), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    questions = [json.loads(line) for line in (bench.BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    answerable = [q for q in questions if q["evidence"]]
    report: dict = {"n_questions": len(answerable), "chunk_size": [], "rerank_pool": []}

    for size in CHUNK_SIZES:
        overlap = size // 8
        _build(bench.INDEX_DIR / f"c{size}", size, overlap)
        from services.retrieval import _load_index_and_meta

        chunks = sum(len(_load_index_and_meta(bench.doc_id(d.name))[1]["chunks"]) for d in bench.CORPUS_DIR.iterdir() if d.suffix.lower() in bench.DOC_TYPES)
        _measure(answerable[:1], True, 4)  # warm-up
        for rerank in (False, True):
            r = {"chunk_size": size, "chunk_overlap": overlap, "chunks": chunks, "rerank": rerank, **_measure(answerable, rerank, 4)}
            report["chunk_size"].append(r)
            print(f"chunk {size:5d} rerank={rerank!s:5}  hit@1={r['hit@1']:.3f} hit@5={r['hit@5']:.3f} mrr={r['mrr@5']:.3f} mh={r['multi_hop_recall@5']} p50={r['latency_ms_p50']}ms", flush=True)

    _use_index_dir(bench.INDEX_DIR / "c1024")
    for f in POOL_FACTORS:
        r = {"pool": bench.TOP_K * f, **_measure(answerable, True, f)}
        report["rerank_pool"].append(r)
        print(f"pool {r['pool']:3d}  hit@1={r['hit@1']:.3f} hit@5={r['hit@5']:.3f} mrr={r['mrr@5']:.3f} mh={r['multi_hop_recall@5']} p50={r['latency_ms_p50']}ms", flush=True)

    # Significance vs the production settings (1024-char chunks, pool 20).
    base_chunk = next(r for r in report["chunk_size"] if r["chunk_size"] == 1024 and r["rerank"])
    base_pool = next(r for r in report["rerank_pool"] if r["pool"] == bench.TOP_K * 4)
    for group, base in (("chunk_size", base_chunk), ("rerank_pool", base_pool)):
        for r in report[group]:
            if r is base or (group == "chunk_size" and not r["rerank"]):
                continue
            r["vs_production"] = {m: paired_bootstrap([x[m] for x in r["_rows"]], [x[m] for x in base["_rows"]]) for m in ("hit@1", "mrr@5")}
            ci = r["vs_production"]["hit@1"]
            tag = r.get("chunk_size", r.get("pool"))
            print(f"{group} {tag}: dHit@1 {ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] {'significant' if ci['significant'] else 'not significant'}")
    for group in ("chunk_size", "rerank_pool"):
        for r in report[group]:
            r.pop("_rows", None)

    if args.write:
        (bench.BENCH / "sweep.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print("wrote evals/benchmark/sweep.json")


if __name__ == "__main__":
    main()
