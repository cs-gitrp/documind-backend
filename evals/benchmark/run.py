"""
Retrieval ablation benchmark: how much does each pipeline stage actually help?

    python -m evals.benchmark.run                    # all configs (HyDE ones need an LLM key)
    python -m evals.benchmark.run --no-llm           # skip HyDE configs (CI, offline)
    python -m evals.benchmark.run --no-llm --gate 'hybrid_rerank:hit@5>=0.85'

Relevance is judged by evidence quotes, not chunk ids, so results stay valid
when chunk size/overlap change. Retrieval runs exactly like the app does
(top_k=5, candidate pool 4x), with indexes built by the app's own ingestion.
HyDE expansions are cached in .cache/ so reruns cost no LLM calls.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parents[1]
INDEX_DIR = Path(os.getenv("BENCH_INDEX_DIR") or BENCH / ".index")     # another folder per embedder (M3)
CACHE_DIR = BENCH / ".cache"
# Must be set before anything imports config / services.
os.environ["INDEX_DIR"] = str(INDEX_DIR)
sys.path.insert(0, str(ROOT))

import config  # noqa: E402,F401  (loads .env; INDEX_DIR above wins)
from evals.benchmark.corpus_utils import (  # noqa: E402
    CORPUS_DIR,
    DOC_TYPES,
    contains_evidence,
    paired_bootstrap,
)

TOP_K = 5
PRODUCTION_CONFIG = "hybrid_rerank"
CHUNK_SIZE, CHUNK_OVERLAP = 1024, 128

# name -> (label, needs_llm, retrieve kwargs builder)
CONFIGS = {
    "dense":            ("Dense only (FAISS)", False),
    "bm25":             ("BM25 only", False),
    "hybrid":           ("Dense + BM25 → RRF", False),
    "hybrid_rerank":    ("+ cross-encoder rerank", False),
    "hyde_rerank_q":    ("+ HyDE (rerank on question)", True),
    "hyde_rerank_hyde": ("+ HyDE (rerank on HyDE text)", True),
}


def doc_id(doc: str) -> str:
    return Path(doc).stem


def corpus_summary(questions: list[dict]) -> list[dict]:
    out = []
    for path in sorted(CORPUS_DIR.iterdir()):
        if path.suffix.lower() not in DOC_TYPES:
            continue
        meta = INDEX_DIR / f"{doc_id(path.name)}_meta.json"
        m = json.loads(meta.read_text()) if meta.exists() else {"chunks": [], "pages": []}
        out.append({
            "file": path.name,
            "pages": max(m["pages"]) if m["pages"] else 0,
            "chunks": len(m["chunks"]),
            "questions": sum(q["doc"] == path.name for q in questions),
        })
    return out


def build_indexes(force: bool = False) -> None:
    from services.ingestion import run_ingestion

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    stamp = INDEX_DIR / "params.json"
    from services.embeddings import REPO, model_id

    want = {"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP}
    if model_id() != REPO:                  # indexes from one embedder are useless to another
        want["embed_model"] = model_id()
    fresh = stamp.exists() and json.loads(stamp.read_text()) == want
    for path in sorted(CORPUS_DIR.iterdir()):
        if path.suffix.lower() not in DOC_TYPES:
            continue
        if not force and fresh and (INDEX_DIR / f"{doc_id(path.name)}.index").exists():
            continue
        info = run_ingestion(str(path), DOC_TYPES[path.suffix.lower()], doc_id(path.name), CHUNK_SIZE, CHUNK_OVERLAP)
        print(f"indexed {path.name}: {info['page_count']} pages, {info['chunk_count']} chunks", flush=True)
    stamp.write_text(json.dumps(want))


class HydeCache:
    def __init__(self) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = CACHE_DIR / "hyde.json"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def get(self, question: str) -> str:
        if question not in self.data:
            from services.query_rewriter import hyde_rewrite

            self.data[question] = hyde_rewrite(question)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        return self.data[question]


def retrieve(name: str, q: dict, hyde: HydeCache | None) -> list[dict]:
    from services.retrieval import retrieve_hybrid

    did, question = doc_id(q["doc"]), q["question"]
    if name == "dense":
        return retrieve_hybrid(did, question, TOP_K, use_bm25=False, use_reranker=False)
    if name == "bm25":
        return retrieve_hybrid(did, question, TOP_K, use_dense=False, use_reranker=False)
    if name == "hybrid":
        return retrieve_hybrid(did, question, TOP_K, use_reranker=False)
    if name == "hybrid_rerank":
        return retrieve_hybrid(did, question, TOP_K)
    assert hyde is not None
    hq = hyde.get(question)
    if name == "hyde_rerank_q":
        return retrieve_hybrid(did, hq, TOP_K, rerank_query=question)
    if name == "hyde_rerank_hyde":
        return retrieve_hybrid(did, hq, TOP_K)
    raise ValueError(name)


def score(q: dict, results: list[dict]) -> dict:
    chunks = [r["chunk"] for r in results]
    # rank (1-based) of the first chunk holding ANY evidence quote
    first = next((i + 1 for i, c in enumerate(chunks) if any(contains_evidence(c, e) for e in q["evidence"])), None)
    found = [any(contains_evidence(c, e) for c in chunks) for e in q["evidence"]]
    return {
        "hit@1": float(first == 1),
        "hit@5": float(first is not None),
        "mrr@5": 1.0 / first if first else 0.0,
        "recall@5": sum(found) / len(found),
        "rank": first,
    }


def run(configs: list[str]) -> dict:
    questions = [json.loads(line) for line in (BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    answerable = [q for q in questions if q["evidence"]]
    hyde = HydeCache() if any(CONFIGS[c][1] for c in configs) else None

    # warm up models so the first config's latency isn't inflated by loading
    retrieve("hybrid_rerank", answerable[0], None)

    report = {"n_questions": len(answerable), "n_unanswerable": len(questions) - len(answerable),
              "top_k": TOP_K, "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
              # what /api/chat uses today (HyDE off, rerank on the user's question)
              "production_config": PRODUCTION_CONFIG,
              "corpus": corpus_summary(questions), "configs": {}}
    for name in configs:
        rows, latencies = [], []
        for q in answerable:
            if hyde and CONFIGS[name][1]:
                hyde.get(q["question"])          # LLM time is excluded from retrieval latency
            t = time.perf_counter()
            res = retrieve(name, q, hyde)
            latencies.append((time.perf_counter() - t) * 1000)
            rows.append({"id": q["id"], "type": q["type"], **score(q, res)})
        agg = {m: round(statistics.mean(r[m] for r in rows), 4) for m in ("hit@1", "hit@5", "mrr@5", "recall@5")}
        by_type = {}
        for t in sorted({r["type"] for r in rows}):
            sub = [r for r in rows if r["type"] == t]
            by_type[t] = {"n": len(sub), "hit@5": round(statistics.mean(r["hit@5"] for r in sub), 4),
                          "recall@5": round(statistics.mean(r["recall@5"] for r in sub), 4)}
        report["configs"][name] = {"label": CONFIGS[name][0], **agg,
                                   "latency_ms_p50": round(statistics.median(latencies), 1),
                                   "by_type": by_type, "per_question": rows}
        print(f"{name:18s} hit@1={agg['hit@1']:.3f} hit@5={agg['hit@5']:.3f} mrr@5={agg['mrr@5']:.3f} "
              f"recall@5={agg['recall@5']:.3f}  p50={report['configs'][name]['latency_ms_p50']}ms", flush=True)
    report["comparisons"] = compare(report["configs"])
    return report


# (candidate, baseline): each step of the pipeline against the one it builds on.
COMPARISONS = [
    ("hybrid", "dense"),
    ("hybrid", "bm25"),
    ("hybrid_rerank", "hybrid"),
    ("hyde_rerank_q", "hybrid_rerank"),
    ("hyde_rerank_hyde", "hybrid_rerank"),
]


def compare(configs: dict) -> list[dict]:
    """Paired bootstrap 95% CIs for each step, so small differences aren't over-read."""
    out = []
    for a, b in COMPARISONS:
        if a not in configs or b not in configs:
            continue
        for metric in ("hit@1", "mrr@5", "hit@5"):
            va = [q[metric] for q in configs[a]["per_question"]]
            vb = [q[metric] for q in configs[b]["per_question"]]
            out.append({"a": a, "b": b, "metric": metric, **paired_bootstrap(va, vb)})
    return out


def to_markdown(report: dict) -> str:
    lines = [
        f"Retrieval ablation on {report['n_questions']} answerable questions over the benchmark corpus "
        f"(top_k={report['top_k']}, chunks {report['chunk_size']}/{report['chunk_overlap']}). "
        "A hit means a top-5 passage contains the question's evidence quote.",
        "",
        "| Configuration | Hit@1 | Hit@5 | MRR@5 | Evidence recall@5 | Multi-hop recall@5 | p50 latency |",
        "|---|---|---|---|---|---|---|",
    ]
    best = report["configs"].get(report.get("production_config", ""))
    for c in report["configs"].values():
        mh = c["by_type"].get("multi_hop", {}).get("recall@5")
        cells = [f"{c[m]:.2f}" for m in ("hit@1", "hit@5", "mrr@5", "recall@5")]
        name = f"**{c['label']}**" if c is best else c["label"]
        lines.append(f"| {name} | {' | '.join(cells)} | {mh:.2f} | {c['latency_ms_p50']:.0f} ms |" if mh is not None
                     else f"| {name} | {' | '.join(cells)} | – | {c['latency_ms_p50']:.0f} ms |")
    lines += ["", "Latency is retrieval only on a laptop CPU (HyDE's LLM call excluded); the production configuration is in bold."]
    comps = [c for c in report.get("comparisons", []) if c["metric"] == "hit@1"]
    if comps:
        labels = {k: v["label"] for k, v in report["configs"].items()}
        lines += ["", "**Is the difference real?** Paired bootstrap, 95% CI on Hit@1 (10,000 resamples):", "",
                  "| Comparison | Δ Hit@1 | 95% CI | |", "|---|---|---|---|"]
        for c in comps:
            verdict = "significant" if c["significant"] else "not significant"
            lines.append(f"| {labels[c['a']]} vs {labels[c['b']]} | {c['mean']:+.2f} | [{c['lo']:+.2f}, {c['hi']:+.2f}] | {verdict} |")
    return "\n".join(lines) + "\n"


def check_gate(report: dict, gate: str) -> bool:
    # format: config:metric>=value[,config:metric>=value]
    ok = True
    for rule in gate.split(","):
        left, threshold = rule.split(">=")
        name, metric = left.split(":")
        got = report["configs"][name.strip()][metric.strip()]
        passed = got >= float(threshold)
        ok &= passed
        print(f"gate {name}:{metric} = {got:.3f} (need >= {threshold}) {'PASS' if passed else 'FAIL'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--no-llm", action="store_true", help="skip configs that need an LLM (HyDE)")
    ap.add_argument("--rebuild", action="store_true", help="rebuild indexes even if present")
    ap.add_argument("--gate", help="e.g. hybrid_rerank:hit@5>=0.85")
    ap.add_argument("--write", action="store_true", help="update RESULTS.md and results.json")
    args = ap.parse_args()

    configs = [c for c in args.configs if not (args.no_llm and CONFIGS[c][1])]
    build_indexes(force=args.rebuild)
    report = run(configs)
    if args.write:
        (BENCH / "results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        (BENCH / "RESULTS.md").write_text("# Retrieval ablation\n\n" + to_markdown(report), encoding="utf-8")
        print("wrote evals/benchmark/RESULTS.md")
    print()
    print(to_markdown(report))
    if args.gate and not check_gate(report, args.gate):
        sys.exit(1)


if __name__ == "__main__":
    main()
