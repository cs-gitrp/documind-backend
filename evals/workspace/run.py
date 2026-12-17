"""
2.1 step A5: does asking across a library find the right document and passage? (no LLM; docs/product/PLAN-2.1.md)

A 7-document library: the 3 benchmark documents (evals/benchmark/corpus) and 4 born-digital public documents from
the tables eval as distractors (one, NIST SP 800-61, is in the same domain as NIST CSF). Every answerable benchmark
question is asked across the whole library with the chats' own retrieval (services/library_search.py: per-document
BM25 + vectors, pooled, one rerank) and, for comparison, inside its own document only (2.0's single-document chat).

  right document   a top-5 passage comes from the question's document
  evidence         a top-5 passage from that document contains the question's evidence quote
Paired bootstrap 95% CI for library vs single document (evidence).

    python -m evals.workspace.run [--write]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH_INDEX = Path(os.getenv("BENCH_INDEX_DIR", ROOT / "evals" / "benchmark" / ".index"))
TABLES_INDEX = Path(os.getenv("TABLES_INDEX_DIR", ROOT / "evals" / "tables" / ".index"))
TARGETS = ["nist-ai-rmf-1.0", "nist-csf-2.0", "northwind-q3-2026"]
DISTRACTORS = ["tables-10050-medicare-and-you-digital", "tables-NIST.SP.800-61r3-digital",
               "tables-financial-stability-report-20241122-digital", "tables-p501-digital"]
TOP_K = 5


def _library() -> Path:
    """One scratch INDEX_DIR holding the seven indexes (copied; the originals stay untouched)."""
    lib = Path(tempfile.mkdtemp(prefix="workspace-eval-"))
    for src, names in ((BENCH_INDEX, TARGETS), (TABLES_INDEX, DISTRACTORS)):
        for n in names:
            for suffix in (".index", "_meta.json"):
                f = src / f"{n}{suffix}"
                if not f.exists():
                    raise SystemExit(f"missing index {f}: build it first (python -m evals.benchmark.run / evals.tables.run)")
                shutil.copy(f, lib / f.name)
    return lib


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    os.environ["INDEX_DIR"] = str(_library())
    sys.path.insert(0, str(ROOT))
    from evals.benchmark.corpus_utils import paired_bootstrap
    from services import library_search
    from services.retrieval import retrieve_hybrid
    from services.text_match import contains_evidence

    docs = [types.SimpleNamespace(id=n, filename=n) for n in TARGETS + DISTRACTORS]
    qs = [json.loads(x) for x in (ROOT / "evals" / "benchmark" / "questions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    qs = [q for q in qs if q.get("evidence")]
    rows = []
    for q in qs:
        target = Path(q["doc"]).stem
        lib = library_search.search(docs, q["question"], top_k=TOP_K)
        own = retrieve_hybrid(target, q["question"], top_k=TOP_K)
        has = lambda chunks: any(contains_evidence(c["chunk"], e) for c in chunks for e in q["evidence"])  # noqa: E731
        lib_target = [c for c in lib if c["doc_id"] == target]
        rows.append({"id": q["id"], "doc": target, "right_doc": bool(lib_target),
                     "first_rank": next((i + 1 for i, c in enumerate(lib) if c["doc_id"] == target), None),
                     "evidence_library": has(lib_target), "evidence_single": has(own),
                     "other_docs": sorted({c["doc_id"] for c in lib if c["doc_id"] != target})})
        print(q["id"], target[:12], "doc" if rows[-1]["right_doc"] else "MISS", "ev-lib" if rows[-1]["evidence_library"] else "-",
              "ev-own" if rows[-1]["evidence_single"] else "-", flush=True)
    n = len(rows)
    lib_ev = [float(r["evidence_library"]) for r in rows]
    own_ev = [float(r["evidence_single"]) for r in rows]
    diff = paired_bootstrap(lib_ev, own_ev)
    rep = {"questions": n, "library_documents": len(docs), "right_document_top5": round(sum(r["right_doc"] for r in rows) / n, 3),
           "right_document_first": round(sum(r["first_rank"] == 1 for r in rows) / n, 3),
           "evidence_top5_library": round(sum(lib_ev) / n, 3), "evidence_top5_single_document": round(sum(own_ev) / n, 3),
           "library_minus_single": diff, "rows": rows}
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
    if args.write:
        (HERE / "results.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
