"""
Draft benchmark questions from real pages, then keep only those whose evidence
quote can be found verbatim on the page. Output is a *draft* for human review;
the reviewed set lives in questions.jsonl.

    python -m evals.benchmark.draft_questions --per-doc 12 --out evals/benchmark/questions.draft.jsonl

How questions are made (recorded here so the benchmark is reproducible):
  * pages are sampled evenly, skipping front matter and near-empty pages
  * the LLM (judge chain, see services/llm_router.py) writes 2 questions per page,
    told to paraphrase rather than reuse the passage's wording
  * each question must carry an exact quote from the page; drafts whose quote
    is not found on the page are dropped automatically
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402,F401  (loads .env)
from evals.benchmark.corpus_utils import load_pages, normalize  # noqa: E402
from services.llm_router import complete  # noqa: E402

PROMPT = """You are writing questions for a retrieval benchmark over a document.

Passage (page {page} of "{title}"):
<<<
{text}
>>>

Write exactly 2 questions a real reader might ask that THIS passage answers.
Rules:
- Paraphrase: do not reuse more than 3 consecutive words from the passage in the question.
- Each question must be answerable from this passage alone, with a short answer.
- Prefer specific facts (names of functions/categories, numbers, definitions, purposes).
- "evidence" must be copied VERBATIM from the passage: 6-20 consecutive words that contain the answer.
- "type" is one of: factual, definition, numeric, purpose.

Return ONLY a JSON array:
[{{"question": "...", "answer": "...", "evidence": "...", "type": "..."}}, ...]"""


def draft_for_page(doc: str, title: str, page: int, text: str) -> list[dict]:
    raw, served = complete(
        "judge",
        [{"role": "user", "content": PROMPT.format(page=page, title=title, text=text[:3500])}],
        temperature=0.3,
        max_tokens=1500,
    )
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    page_norm = normalize(text)
    kept = []
    for it in items:
        ev = str(it.get("evidence", ""))
        if len(ev.split()) < 5 or normalize(ev) not in page_norm:
            continue
        kept.append({
            "doc": doc,
            "question": str(it.get("question", "")).strip(),
            "answer": str(it.get("answer", "")).strip(),
            "evidence": [ev.strip()],
            "type": str(it.get("type", "factual")).strip(),
            "page": page,
            "drafted_by": f"{served.provider}:{served.model}",
        })
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-doc", type=int, default=12, help="pages to sample per document")
    ap.add_argument("--docs", nargs="*", default=["nist-ai-rmf-1.0.pdf", "nist-csf-2.0.pdf"])
    ap.add_argument("--out", default=str(ROOT / "evals/benchmark/questions.draft.jsonl"))
    args = ap.parse_args()

    out = []
    for doc in args.docs:
        pages = [p for p in load_pages(doc) if p["page"] > 3 and len(p["text"].split()) > 120]
        step = max(1, len(pages) // args.per_doc)
        sample = pages[::step][: args.per_doc]
        title = doc.rsplit(".", 1)[0]
        for p in sample:
            got = draft_for_page(doc, title, p["page"], p["text"])
            print(f"{doc} p{p['page']}: kept {len(got)}", flush=True)
            out.extend(got)
    Path(args.out).write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in out) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} drafts to {args.out}")


if __name__ == "__main__":
    main()
