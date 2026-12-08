"""
C1 check: are suggested follow-ups answerable? (PRD target: >= 90%, "no dead ends").

For each seed question: answer it with the production RAG path, ask for follow-ups, then answer every
follow-up with the same path and count the ones the document can't answer (the model's refusal).

Seeds are written for this check (not benchmark questions), so the generator is never tuned on the
benchmark. Runs on any provider; use LLM_PROVIDERS=gemini to keep Groq's daily quota for the live app.

    LLM_PROVIDERS=gemini python -m evals.followups.run
"""

from __future__ import annotations

import json
import time
from pathlib import Path

SEEDS = {
    "northwind-q3-2026.txt": ["Give me a summary of this report.", "How did the company do this quarter?",
                              "What should I know about the risks?"],
    "nist-ai-rmf-1.0.pdf": ["What is this framework for?", "Who is this document written for?",
                            "How should an organisation start managing AI risk?"],
    "nist-csf-2.0.pdf": ["What changed in this version?", "What are the main parts of the framework?",
                         "How would a small company use this?"],
}
OUT = Path(__file__).with_name("results.json")


def answer(doc: str, question: str) -> tuple[str, list[dict]]:
    from services.injection import GuardedStream
    from services.llm import build_messages, stream_response
    from services.retrieval import retrieve_hybrid

    chunks = retrieve_hybrid(doc, question, top_k=5, rerank_query=question)
    messages, fence = build_messages(question, chunks, "balanced")
    g = GuardedStream(stream_response(messages, 0.3), chunks, fence)
    for _ in g:
        pass
    return g.report["text"], chunks


def main() -> None:
    # Order matters: the benchmark module points INDEX_DIR at its own indexes, so it must load before config.
    from evals.benchmark import run as bench  # isort: skip
    import config  # noqa: F401  # isort: skip  (loads .env)
    from services.followups import _is_refusal, suggest  # isort: skip

    bench.build_indexes()
    rows, t_suggest = [], []
    for name, seeds in SEEDS.items():
        doc = bench.doc_id(name)
        for seed in seeds:
            ans, chunks = answer(doc, seed)
            t0 = time.perf_counter()
            result = suggest(seed, ans, chunks, doc)
            qs = result["questions"]
            t_suggest.append(time.perf_counter() - t0)
            for q in qs:
                a, _ = answer(doc, q)
                rows.append({"doc": name, "seed": seed, "kind": result["kind"], "followup": q, "answerable": not _is_refusal(a), "answer": a[:240]})
                print(("ok   " if rows[-1]["answerable"] else "DEAD ") + q, flush=True)
            if not qs:
                rows.append({"doc": name, "seed": seed, "followup": None, "answerable": None, "answer": None})
                print(f"none for: {seed}", flush=True)
    rated = [r for r in rows if r["followup"]]
    ok = sum(r["answerable"] for r in rated)
    summary = {
        "seeds": sum(len(v) for v in SEEDS.values()),
        "suggestions": len(rated),
        "per_answer": round(len(rated) / sum(len(v) for v in SEEDS.values()), 2),
        "answerable": ok,
        "answerable_rate": round(ok / len(rated), 3) if rated else None,
        "recovery_suggestions": sum(r.get("kind") == "recovery" for r in rated),
        "suggest_seconds_p50": round(sorted(t_suggest)[len(t_suggest) // 2], 2),
        "target": 0.9,
    }
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
