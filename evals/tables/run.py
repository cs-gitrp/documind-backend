"""
U1 tables and charts: do answers get better when tables and charts are read from the page image?

    python -m evals.tables.run [--retrieval] [--answers] [--limit N]

23 questions (questions.jsonl) whose answers sit in a table cell or a chart, on 7 pages of 4 public documents
(Medicare & You, the Fed's Financial Stability Report, IRS Pub. 501, NIST SP 800-61r3). The ground truth was
written from the page images, never from extracted text. Kinds:
  checkmark  which column a tick is in (text extraction keeps a bare "✓")
  merged     cells spanning rows (the HSA timing chart)
  numeric    a numbers table with an empty cell (the text can't show which column is empty)
  simple     plain row-ordered tables, where text extraction already reads fine (the control)
  priority   a column of High/Medium/Low
  chart      a value printed in a chart (Median = 15.72) or one read off its line

Each whole document is indexed four ways through the real ingestion path:
  digital            born-digital text layer (what production does today)
  digital+vision     + the table and chart chunks services/page_vision.py builds from the models' outputs
  scanned            the same document "printed and scanned" (200 dpi image-only PDF -> RapidOCR, U1 CPU path)
  scanned+vision     + the same vision chunks (the page model reads a page image either way)
Model outputs come from `evals.tables.vision` (model_outputs/, committed). Only the eval pages get vision
chunks here; in production every picked page would (select_pages, at most VISION_MAX_PAGES), so the
question is also reported against what production would pick.

--retrieval  no LLM: is the right page in the top 5, and for value questions is the value in a top-5 chunk
--answers    the production RAG answer (hardened prompt + output guard), judged against the reference by
             the strict judge in evals/benchmark/answers.py; value questions are also checked by string match
Writes results.json + RESULTS.md here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

from evals.benchmark import (
    answers as A,  # noqa: I001  (imports the benchmark, which sets INDEX_DIR)
)
from evals.benchmark.corpus_utils import paired_bootstrap

HERE = Path(__file__).resolve().parent
INDEX = HERE / ".index"
SCANS = HERE / ".scans"
OUTPUTS = HERE / "model_outputs"
CORPUS = Path(os.getenv("TRAINING_CORPUS", "G:/chandan/.cache/training-corpus"))   # training/corpus.py fetches it
CONDITIONS = ("digital", "digital+vision", "scanned", "scanned+vision")
TOP_K = 5


def _point_services_at_our_index() -> None:
    import services.ingestion as ingestion
    import services.retrieval as retrieval

    INDEX.mkdir(parents=True, exist_ok=True)
    ingestion.INDEX_DIR = str(INDEX)
    retrieval.INDEX_DIR = str(INDEX)


def questions() -> list[dict]:
    return [json.loads(x) for x in (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def doc_id(file: str, condition: str) -> str:
    return f"tables-{Path(file).stem}-{condition.replace('+', '-')}"


def vision_items(file: str, pages: list[int], pdf: Path) -> tuple[list[dict], dict]:
    """The chunks page_vision builds; cells are checked against `pdf` (the scan's OCR words for scanned)."""
    from services import page_vision as pv

    doclangs, charts = {}, {}
    for p in pages:
        f = OUTPUTS / f"{file}.p{p}.doclang"
        if f.exists():
            doclangs[p] = f.read_text(encoding="utf-8")
        for fig in sorted(OUTPUTS.glob(f"{file}.p{p}.fig*.json")):
            k = int(fig.name.rsplit(".fig", 1)[1].split(".")[0])
            charts[(p, k)] = json.loads(fig.read_text(encoding="utf-8"))
    # vision.py numbers every picture on a page; page_vision numbers the charts only. Map one to the other.
    rekeyed = {}
    for p, dl in doclangs.items():
        _, figures = pv.parse(dl, p)
        chart_k = [k for k, f in enumerate(figures, 1) if f.is_chart]
        for n, k in enumerate(chart_k, 1):
            if (p, k) in charts:
                rekeyed[(p, n)] = charts[(p, k)]
    return pv.chunks_from(str(pdf), doclangs, rekeyed)


def build(qs: list[dict]) -> dict:
    from evals.scanned.run import scan
    from services import page_vision as pv
    from services.ingestion import run_ingestion

    info = {}
    rng = random.Random(0)
    for file in sorted({q["file"] for q in qs}):
        pages = sorted({q["page"] for q in qs if q["file"] == file})
        src = CORPUS / file
        for base in ("digital", "scanned"):
            did = doc_id(file, base)
            if not (INDEX / f"{did}_meta.json").exists():
                if base == "digital":
                    path = src
                else:
                    SCANS.mkdir(parents=True, exist_ok=True)
                    import evals.scanned.run as scanned_mod

                    scanned_mod.SCANS = SCANS                       # keep this eval's scans with it
                    pdf = scan(src, "clean", rng)
                    path = SCANS / f"{did}.work.pdf"                 # ingestion writes the OCR text layer into it
                    shutil.copy(pdf, path)
                t = time.perf_counter()
                r = run_ingestion(str(path), "pdf", did, 1024, 128)
                info[did] = {"pages": r["page_count"], "chunks": r["chunk_count"],
                             "ocr_pages": (r["report"] or {}).get("ocr_pages", 0), "seconds": round(time.perf_counter() - t, 1)}
                print("indexed", did, info[did], flush=True)
            vid = doc_id(file, base + "+vision")
            for suffix in (".index", "_meta.json"):
                shutil.copy(INDEX / f"{did}{suffix}", INDEX / f"{vid}{suffix}")
            pdf = src if base == "digital" else SCANS / f"{did}.work.pdf"
            items, stats = vision_items(file, pages, pdf)
            pv.add_chunks(vid, items, index_dir=INDEX)
            info[vid] = {**stats, "chunks_added": len(items)}
        import fitz

        picked = pv.select_pages(str(src), ["text"] * len(fitz.open(src)))
        info[f"{file}:production_pick"] = {"pages": picked, "eval_pages_picked": [p for p in pages if p in picked]}
    return info


def _retrieve(q: dict, condition: str) -> list[dict]:
    from services.retrieval import retrieve_hybrid

    return retrieve_hybrid(doc_id(q["file"], condition), q["question"], TOP_K)


def _has_value(text: str, q: dict) -> bool:
    t = text.lower().replace("\u2212", "-")
    return any(v.lower().replace("\u2212", "-") in t for v in q["values"])


def retrieval_scores(qs: list[dict]) -> dict:
    out = {}
    for c in CONDITIONS:
        rows = []
        for q in qs:
            res = _retrieve(q, c)
            page_hit = any(r["page"] == q["page"] for r in res)
            value_hit = any(r["page"] == q["page"] and _has_value(r["chunk"], q) for r in res) if q["values"] else None
            rows.append({"id": q["id"], "page_hit": page_hit, "value_hit": value_hit,
                         "kinds": [r.get("kind", "text") for r in res]})
        out[c] = rows
    return out


def _fence(q: dict, condition: str):
    from services.injection import Fence

    h = hashlib.sha256(f"tables\x1f{condition}\x1f{q['file']}\x1f{q['question']}".encode("utf-8")).hexdigest()
    return Fence(nonce=h[:8], canary="dm-" + h[8:20])


def answer(q: dict, condition: str, cache: A.Cache) -> dict:
    from services.injection import guard_output
    from services.llm import build_messages

    chunks = _retrieve(q, condition)
    fence = _fence(q, condition)
    messages, _ = build_messages(q["question"], chunks, "balanced", fence=fence)
    key = A._key("answer", "tables-v1", json.dumps(messages, ensure_ascii=False))
    hit = cache.get(key)
    if hit is None:
        text, served = A._complete_patiently("answer", messages, temperature=0.2, max_tokens=1500)
        hit = {"text": text, "model": served}
        cache.put(key, hit)
    return {**hit, "text": guard_output(hit["text"], chunks, fence)["text"], "chunks": chunks}


def answer_scores(qs: list[dict], limit: int | None) -> dict:
    cache = A.Cache("tables-answers.json")
    # Conditions take turns per question, so a free tier slowing down mid-run affects all four alike.
    out: dict[str, list] = {c: [] for c in CONDITIONS}
    for q in qs[:limit]:
        for c in CONDITIONS:
            rows = out[c]
            ans = answer(q, c, cache)
            v = A.judge(q, ans, cache).get("verdict") or {}
            correct = A.SCORE.get(v.get("correct"), 0.0)
            rows.append({"id": q["id"], "kind": q["kind"], "correct": correct, "abstained": bool(v.get("abstained")),
                         "value_in_answer": _has_value(ans["text"], q) if q["values"] else None,
                         "used_vision": any(ch.get("kind") for ch in ans["chunks"]), "answer": ans["text"][:400],
                         "model": ans["model"]})
            print(c, q["id"], correct, flush=True)
    return out


def summarize(qs: list[dict], ret: dict | None, ans: dict | None) -> dict:
    rep = {"questions": len(qs), "kinds": {k: sum(q["kind"] == k for q in qs) for k in sorted({q["kind"] for q in qs})}}
    if ret:
        rep["retrieval"] = {c: {"page_in_top5": statistics.mean(r["page_hit"] for r in rows),
                                "value_in_top5": statistics.mean(r["value_hit"] for r in rows if r["value_hit"] is not None)}
                            for c, rows in ret.items()}
    if ans:
        by = {}
        for c, rows in ans.items():
            by[c] = {"correct": round(statistics.mean(r["correct"] for r in rows), 3),
                     "by_kind": {k: round(statistics.mean(r["correct"] for r in rows if r["kind"] == k), 3)
                                 for k in rep["kinds"] if any(r["kind"] == k for r in rows)},
                     "abstained": sum(r["abstained"] for r in rows),
                     "value_match": round(statistics.mean(r["value_in_answer"] for r in rows if r["value_in_answer"] is not None), 3)}
        for a, b in (("digital", "digital+vision"), ("scanned", "scanned+vision")):
            x = [r["correct"] for r in ans[a]]
            y = [r["correct"] for r in ans[b]]
            by[f"{b} vs {a}"] = {"diff": round(statistics.mean(y) - statistics.mean(x), 3), "ci": paired_bootstrap(y, x)}      # y - x, like diff
        rep["answers"] = by
    return rep


def to_markdown(rep: dict, build_info: dict) -> str:
    lines = ["# U1 tables and charts: answers with and without the page models", "",
             f"{rep['questions']} questions: " + ", ".join(f"{k} {n}" for k, n in rep["kinds"].items()) + ".", ""]
    if "answers" in rep:
        lines += ["| Condition | Correct | " + " | ".join(rep["kinds"]) + " | Declined |", "|---|---|" + "---|" * len(rep["kinds"]) + "---|"]
        for c in CONDITIONS:
            a = rep["answers"][c]
            lines.append(f"| {c} | {a['correct']:.0%} | " + " | ".join(f"{a['by_kind'].get(k, 0):.0%}" for k in rep["kinds"]) + f" | {a['abstained']} |")
        for k in ("digital+vision vs digital", "scanned+vision vs scanned"):
            d = rep["answers"][k]
            lines.append(f"\n{k}: {d['diff']:+.0%} (95% CI {d['ci']['lo']:+.0%} to {d['ci']['hi']:+.0%})")
    if "retrieval" in rep:
        lines += ["", "| Condition | Right page in top 5 | Value in a top-5 chunk |", "|---|---|---|"]
        for c in CONDITIONS:
            r = rep["retrieval"][c]
            lines.append(f"| {c} | {r['page_in_top5']:.0%} | {r['value_in_top5']:.0%} |")
    picks = {k.split(":")[0]: v for k, v in build_info.items() if k.endswith(":production_pick")}
    if picks:
        lines += ["", "Pages production would read (select_pages, cap 12):"]
        lines += [f"- {f}: eval pages picked {v['eval_pages_picked']}" for f, v in picks.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    _point_services_at_our_index()
    qs = questions()
    info = build(qs)
    ret = retrieval_scores(qs) if (a.retrieval or not a.answers) else None
    ans = answer_scores(qs, a.limit) if a.answers else None
    rep = summarize(qs, ret, ans)
    out = {"report": rep, "build": info, "retrieval": ret, "answers": ans}
    (HERE / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / "RESULTS.md").write_text(to_markdown(rep, info), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    sys.exit(main())
