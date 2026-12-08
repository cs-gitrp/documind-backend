"""
S1 check: build the brief for every benchmark-corpus document and verify the PRD's promises.

  * every summary sentence, key number and glossary term cites a passage (structured.py enforces it)
  * every key number's value appears verbatim in a cited passage
  * every suggested question is answerable (answered by the production RAG path without a refusal)
  * cost and time per brief

    LLM_PROVIDERS=gemini python -m evals.brief.run
"""

from __future__ import annotations

import json
import time
from pathlib import Path

OUT = Path(__file__).with_name("results.json")


def main() -> None:
    # Order matters: the benchmark module points INDEX_DIR at its own indexes, so it must load before config.
    from evals.benchmark import run as bench  # isort: skip
    import config  # noqa: F401  # isort: skip  (loads .env)
    from evals.followups.run import answer  # isort: skip
    from services import brief, tracing  # isort: skip
    from services.followups import _is_refusal  # isort: skip

    bench.build_indexes()
    results = {}
    for path in sorted(bench.CORPUS_DIR.iterdir()):
        if path.suffix.lower() not in bench.DOC_TYPES:
            continue
        doc = bench.doc_id(path.name)
        trace = tracing.RequestTrace("brief-eval", metadata={"doc": path.name})
        tracing.bind(trace)
        t0 = time.perf_counter()
        out = brief.build(doc, path.name, str(path), lambda m, pct=None: print(f"  {m}", flush=True), index_dir=bench.INDEX_DIR)
        secs = time.perf_counter() - t0
        s = trace.summary()
        tracing.bind(None)
        p = out.payload
        meta = json.loads((Path(bench.INDEX_DIR) / f"{doc}_meta.json").read_text(encoding="utf-8"))
        def verbatim(k):
            import re
            text = " ".join(meta["chunks"][c["chunk_id"]] for c in k["cites"]).replace(" ", " ")
            return all(g.rstrip(".,") in text for g in re.findall(r"\d[\d,.]*", k["value"]))
        q_ok = []
        for q in p["questions"]:
            a, _ = answer(doc, q)
            q_ok.append(not _is_refusal(a))
            print(("  ok   " if q_ok[-1] else "  DEAD ") + q, flush=True)
        results[path.name] = {
            "title": p["title"],
            "summary_sentences": len(p["summary"]),
            "summary_all_cited": all(x["cites"] for x in p["summary"]),
            "key_numbers": len(p["key_numbers"]),
            "key_numbers_cited_and_verbatim": all(k["cites"] and verbatim(k) for k in p["key_numbers"]),
            "glossary": len(p["glossary"]),
            "outline": len(p["outline"]), "outline_source": p["outline"][0]["source"] if p["outline"] else None,
            "questions": len(p["questions"]), "questions_answerable": sum(q_ok),
            "stats": p["stats"], "seconds": round(secs, 1),
            "llm_calls": s["llm_calls"], "tokens": s["tokens_in"] + s["tokens_out"], "models": out.models,
            "brief": p,
        }
        r = results[path.name]
        print(f"{path.name}: {r['summary_sentences']} sentences, {r['key_numbers']} numbers (verbatim+cited: "
              f"{r['key_numbers_cited_and_verbatim']}), {r['glossary']} terms, outline {r['outline']} ({r['outline_source']}), "
              f"questions {r['questions_answerable']}/{r['questions']} answerable, {r['seconds']}s, {r['tokens']} tokens, "
              f"{r['llm_calls']} calls", flush=True)
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
