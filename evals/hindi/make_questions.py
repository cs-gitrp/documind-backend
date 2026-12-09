"""
T4: draft Hindi and Hinglish versions of the 54 benchmark questions (reviewed by hand before use).

    LLM_PROVIDERS=gemini python -m evals.hindi.make_questions

Writes evals/hindi/questions_hi.jsonl: id, doc, question_en, question (Hindi, Devanagari), question_hinglish,
evidence and answer (unchanged English references: retrieval and judging are scored against the same evidence).
Translating questions is not tuning: no prompt or model is changed using them.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = """Translate this question for an evaluation of a Hindi-speaking user asking about an English document.

1. "hindi": natural, everyday Hindi in Devanagari, the way an educated Indian user would type or say it.
   Keep names, acronyms and technical terms that Indians normally say in English as they are (AI RMF, CSF,
   Northwind, Atlas, Q3, SOC 2), in Latin script.
2. "hinglish": the same question in Hinglish (Hindi written in Latin script, mixing English words naturally).

Keep the meaning exactly; don't add or drop details. Return ONLY JSON: {{"hindi": "...", "hinglish": "..."}}

Question: {question}"""


def main() -> None:
    from evals.benchmark import run as bench  # isort: skip
    import config  # noqa: F401  # isort: skip
    from services.claim_check import parse_json_object  # isort: skip
    from services.llm_router import complete  # isort: skip

    out = HERE / "questions_hi.jsonl"
    done = {json.loads(line)["id"]: json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else {}
    rows = []
    for line in (bench.BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        if q["id"] in done:
            rows.append(done[q["id"]])
            continue
        raw, _ = complete("answer", [{"role": "user", "content": PROMPT.format(question=q["question"])}], temperature=0.2, max_tokens=600)
        t = parse_json_object(raw) or {}
        rows.append({"id": q["id"], "doc": q["doc"], "type": q.get("type"), "question_en": q["question"],
                     "question": t.get("hindi", "").strip(), "question_hinglish": t.get("hinglish", "").strip(),
                     "evidence": q["evidence"], "answer": q["answer"]})
        print(q["id"], rows[-1]["question"], "|", rows[-1]["question_hinglish"], flush=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
