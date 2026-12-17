"""
Phase 4 checks against the PRD's promises, on the benchmark-corpus documents.

  python -m evals.see.run maps     S3: every node cited; an independent judge re-checks a sample of concept
                                   descriptions and links against their passages (target: >= 90% supported)
  python -m evals.see.run study    U3: the same judge on every quiz question with its correct answer (>= 95%)
  python -m evals.see.run levels   U2: 15 benchmark questions answered at simple / standard / expert:
                                   Flesch-Kincaid grade (lower = easier) and groundedness (judge), paired

The judge is the "judge" role (a stronger model than the pipeline's own "verify" step), so the check is
independent of the verification the features already do. Results: evals/see/results.json (merged per part).
"""

from __future__ import annotations

import json
import random
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results.json"

JUDGE = """Does the passage support the statement? "yes" if the passage states it (paraphrase is fine), "partial" if
the core is there but it adds a detail the passage doesn't state, "no" otherwise.

PASSAGE:
{passage}

STATEMENT: {statement}

Return ONLY JSON: {{"label": "yes" | "partial" | "no"}}"""


def judge(statement: str, passage: str) -> str | None:
    from services.claim_check import parse_json_object
    from services.llm_router import AllProvidersFailed, complete

    try:
        raw, _ = complete("judge", [{"role": "user", "content": JUDGE.format(passage=passage[:12000], statement=statement)}],
                          temperature=0.0, max_tokens=2000)
    except AllProvidersFailed:
        return None
    label = (parse_json_object(raw) or {}).get("label")
    return label if label in ("yes", "partial", "no") else None


def _syllables(word: str) -> int:
    w = word.lower()
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups) - (1 if w.endswith("e") and len(groups) > 1 else 0)
    return max(1, n)


def fk_grade(text: str) -> float:
    """Flesch-Kincaid grade level of plain text (citations and Markdown removed)."""
    t = re.sub(r"\[\d+\]|【[^】]*】|[*#|`>_]", " ", text)
    sentences = max(1, len(re.findall(r"[.!?]+(\s|$)", t)))
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", t)
    if not words:
        return 0.0
    return round(0.39 * len(words) / sentences + 11.8 * sum(map(_syllables, words)) / len(words) - 15.59, 2)


def _docs(bench):
    return [(p.name, bench.doc_id(p.name)) for p in sorted(bench.CORPUS_DIR.iterdir()) if p.suffix.lower() in bench.DOC_TYPES]


def run_maps(bench) -> dict:
    from services import concept_map
    from services.brief import load_chunks

    out = {}
    rng = random.Random(0)
    for name, doc in _docs(bench):
        g = concept_map.build(doc, lambda m, pct=None: print(f"  {name}: {m}", flush=True)).payload
        chunks = {c["chunk_id"]: c["chunk"] for c in load_chunks(doc, bench.INDEX_DIR)}
        items = [(f"{n['label']}: {n['description']}", n["cites"]) for n in g["nodes"]]
        labels = {n["id"]: n["label"] for n in g["nodes"]}
        items += [(f"{labels[e['source']]} {e['label']} {labels[e['target']]}", e["cites"]) for e in g["edges"]]
        sample = rng.sample(items, min(40, len(items)))
        verdicts = [judge(s, "\n\n".join(chunks.get(c["chunk_id"], "") for c in cites)) for s, cites in sample]
        got = [v for v in verdicts if v]
        out[name] = {"unjudged": len(verdicts) - len(got), "nodes": len(g["nodes"]), "edges": len(g["edges"]), "communities": g["communities"],
                     "nodes_cited": round(sum(bool(n["cites"]) for n in g["nodes"]) / max(len(g["nodes"]), 1), 4),
                     "judged": len(got), "supported": round(sum(v in ("yes", "partial") for v in got) / max(len(got), 1), 4),
                     "fully_supported": round(sum(v == "yes" for v in got) / max(len(got), 1), 4), "stats": g["stats"]}
        print(name, out[name], flush=True)
    return out


def run_study(bench) -> dict:
    from services import study
    from services.brief import load_chunks

    out = {}
    for name, doc in _docs(bench):
        s = study.build(doc, lambda m, pct=None: print(f"  {name}: {m}", flush=True)).payload
        chunks = {c["chunk_id"]: c["chunk"] for c in load_chunks(doc, bench.INDEX_DIR)}
        verdicts = []
        for q in s["questions"]:
            statement = f"{q['question']} Answer: {q['options'][q['answer']]}. {q['explanation']}"
            verdicts.append(judge(statement, "\n\n".join(chunks.get(c["chunk_id"], "") for c in q["cites"])))
        got = [v for v in verdicts if v]
        backs = [judge(f"{c['front']}: {c['back']}", "\n\n".join(chunks.get(x["chunk_id"], "") for x in c["cites"])) for c in s["cards"]]
        cards = [v for v in backs if v]
        out[name] = {"questions": len(s["questions"]), "cards": len(s["cards"]), "judged": len(got), "cards_judged": len(cards),
                     "unjudged": len(verdicts) - len(got) + len(backs) - len(cards),
                     "cards_supported": round(sum(v in ("yes", "partial") for v in cards) / max(len(cards), 1), 4),
                     "answers_supported": round(sum(v in ("yes", "partial") for v in got) / max(len(got), 1), 4),
                     "stats": s["stats"]}
        print(name, out[name], flush=True)
    return out


def run_levels(bench) -> dict:
    from services.claim_check import check_answer
    from services.conversation import Turn
    from services.llm import build_messages, stream_response
    from services.retrieval import retrieve_hybrid

    questions = [json.loads(line) for line in (bench.BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    questions = [q for q in questions if q["type"] != "unanswerable"][::3][:15]
    rows = []
    for q in questions:
        chunks = retrieve_hybrid(bench.doc_id(q["doc"]), q["question"], top_k=5, rerank_query=q["question"])
        row = {"id": q["id"]}
        for level in ("simple", "standard", "expert"):
            turn = Turn(q["question"], q["question"], False, [], level=level)
            messages, _ = build_messages(q["question"], chunks, "balanced", turn=turn)
            text = "".join(stream_response(messages, 0.2))
            claims = check_answer(text, chunks, role="judge") or []
            factual = [c for c in claims if c["supported"] in ("yes", "partial", "no")]
            row[level] = {"grade": fk_grade(text), "words": len(text.split()),
                          "grounded": round(sum(c["supported"] in ("yes", "partial") for c in factual) / max(len(factual), 1), 4)}
        rows.append(row)
        print(row, flush=True)

    def paired(a: str, b: str, key: str) -> dict:
        d = [r[a][key] - r[b][key] for r in rows]
        rng = random.Random(0)
        boots = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(2000))
        return {"mean": round(statistics.mean(d), 3), "lo": round(boots[50], 3), "hi": round(boots[1949], 3)}

    return {"questions": len(rows),
            "grade": {lv: round(statistics.mean(r[lv]["grade"] for r in rows), 2) for lv in ("simple", "standard", "expert")},
            "grounded": {lv: round(statistics.mean(r[lv]["grounded"] for r in rows), 4) for lv in ("simple", "standard", "expert")},
            "simple_vs_standard": {"grade": paired("simple", "standard", "grade"), "grounded": paired("simple", "standard", "grounded")},
            "expert_vs_standard": {"grade": paired("expert", "standard", "grade"), "grounded": paired("expert", "standard", "grounded")},
            "rows": rows}


def main() -> None:
    from evals.benchmark import run as bench  # isort: skip  (points INDEX_DIR at the benchmark's indexes first)
    import config  # noqa: F401  # isort: skip

    from evals import patient

    patient.install()                      # judge calls wait out rate limits and are cached (resumable runs)
    part = sys.argv[1] if len(sys.argv) > 1 else "maps"
    bench.build_indexes()
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    res[part] = {"maps": run_maps, "study": run_study, "levels": run_levels}[part](bench)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
