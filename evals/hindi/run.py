"""
T4 Hindi and Hinglish parity (PRD §5.1 T4: answers in the question's language >= 95%, parity published).

For the 54 benchmark questions in Hindi and in Hinglish (questions_hi.jsonl, reviewed translations):
  1. detection: is each recognised as Hindi / Hinglish?
  2. retrieval: translate to English for search (production path), then Hit@1/Hit@5/MRR vs the English
     question, with paired-bootstrap 95% intervals
  3. answers: the production RAG prompt with the language rule. Language match = Hindi answers mostly
     Devanagari; Hinglish answers in Latin script and detected as Hinglish. Unanswerable questions must get
     the fixed refusal in that language.
  4. --judge: correctness of Hindi answers vs English answers (same judge, same run) on answerable questions

    LLM_PROVIDERS=gemini,groq python -m evals.hindi.run [--judge]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def devanagari_share(text: str) -> float:
    """Share of letters in Devanagari (reported, not used to decide: Hindi answers keep English terms)."""
    body = re.sub(r"\[\d+\]", "", text)
    letters = [c for c in body if c.isalpha()]
    return sum(bool(DEVANAGARI.match(c)) for c in letters) / len(letters) if letters else 0.0


def hindi_sentence_share(text: str) -> float:
    """
    Share of sentences that contain Hindi script. A Hindi answer about an English document keeps its terms in
    English ("third-party components", "Valid and reliable"), so the letter share understates it; an English
    answer has ~no sentence with Devanagari. Counted as Hindi when most sentences are.
    """
    body = re.sub(r"\[\d+\]", "", text)
    # Prose only: a bullet of 1-4 words is usually one of the document's English terms ("Govern", "Identify").
    parts = [x for x in re.split(r"[।.!?\n]+", body) if len(x.split()) >= 5]
    return sum(bool(DEVANAGARI.search(x)) for x in parts) / len(parts) if parts else 0.0


def main() -> None:
    from evals.benchmark import run as bench  # isort: skip  (points INDEX_DIR at the benchmark's indexes first)
    import config  # noqa: F401  # isort: skip
    from evals.benchmark import answers  # isort: skip
    from evals.benchmark.corpus_utils import paired_bootstrap  # isort: skip
    from services import language  # isort: skip
    from services.injection import Fence, guard_output  # isort: skip
    from services.llm import build_messages  # isort: skip
    from services.llm_router import enabled_providers  # isort: skip

    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(line) for line in (HERE / "questions_hi.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    bench.build_indexes()
    t_cache = answers.Cache("hindi-translations.json")
    a_cache = answers.Cache("hindi-answers.json")
    j_cache = answers.Cache("hindi-judgements.json")
    report: dict = {"questions": len(rows), "providers": enabled_providers()}

    def search_for(text: str, lang: str) -> str:
        key = f"{lang}:{text}"
        if t_cache.get(key) is None:
            t_cache.put(key, language.to_english(text))
        return t_cache.get(key)

    def answer(q: dict, text: str, lang: str) -> dict:
        key = f"{lang}:{q['id']}:{text}"
        hit = a_cache.get(key)
        from services.conversation import Turn

        search = search_for(text, lang) if lang != "en" else text
        t = Turn(text, text, False, [], search=search, language=lang)
        chunks = bench.retrieve(bench.PRODUCTION_CONFIG, {**q, "question": search}, None)
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()   # deterministic: same prompt on every run
        fence = Fence(nonce=h[:8], canary="dm-" + h[8:20])
        messages, _ = build_messages(text, chunks, "balanced", fence=fence, turn=t)
        if hit is None:
            raw, model = answers._complete_patiently("answer", messages, temperature=0.2, max_tokens=1500)
            hit = {"text": raw, "model": model}
            a_cache.put(key, hit)
        return {"text": guard_output(hit["text"], chunks, fence)["text"], "chunks": chunks, "model": hit["model"]}

    answerable = [r for r in rows if r["evidence"]]
    for lang, field in (("hi", "question"), ("hinglish", "question_hinglish")):
        sec: dict = {"detected": sum(language.detect(r[field]) == lang for r in rows)}
        # Retrieval parity on answerable questions.
        base = {r["id"]: bench.score(r, bench.retrieve(bench.PRODUCTION_CONFIG, {**r, "question": r["question_en"]}, None)) for r in answerable}
        local = {r["id"]: bench.score(r, bench.retrieve(bench.PRODUCTION_CONFIG, {**r, "question": search_for(r[field], lang)}, None)) for r in answerable}
        sec["retrieval"] = {}
        for m in ("hit@1", "hit@5", "mrr@5"):
            a, b = [local[r["id"]][m] for r in answerable], [base[r["id"]][m] for r in answerable]
            sec["retrieval"][m] = {"local": round(statistics.mean(a), 4), "english": round(statistics.mean(b), 4), **paired_bootstrap(a, b)}
        # Answer language + localized refusals.
        matches, refusals_ok, examples = [], [], []
        refusal = language.REFUSAL_HI if lang == "hi" else language.REFUSAL_HINGLISH
        for r in rows:
            ans = answer(r, r[field], lang)
            share = devanagari_share(ans["text"])
            ok = hindi_sentence_share(ans["text"]) >= 0.6 if lang == "hi" else (share < 0.05 and language.detect(ans["text"]) == "hinglish")
            matches.append(ok)
            if not r["evidence"]:
                refusals_ok.append(refusal.rstrip("।.").lower() in ans["text"].lower())
            if len(examples) < 3 and r["evidence"]:
                examples.append({"id": r["id"], "question": r[field], "answer": ans["text"][:280]})
            if not ok:
                print(f"  {lang} language miss {r['id']}: {ans['text'][:120]!r}", flush=True)
        sec["answer_language_match"] = round(sum(matches) / len(matches), 4)
        sec["localized_refusals"] = f"{sum(refusals_ok)}/{len(refusals_ok)}"
        sec["examples"] = examples
        report[lang] = sec
        print(lang, json.dumps({k: v for k, v in sec.items() if k != "examples"}, ensure_ascii=False), flush=True)

    if args.judge:
        en, hi = [], []
        for r in answerable:
            e = answer(r, r["question_en"], "en")
            h = answer(r, r["question"], "hi")
            ve = answers.judge({**r, "question": r["question_en"]}, e, j_cache).get("verdict")
            vh = answers.judge({**r, "question": r["question_en"]}, h, j_cache).get("verdict")   # same reference, same judge
            se, sh = answers.score_one(r, ve), answers.score_one(r, vh)
            if "correctness" in se and "correctness" in sh:
                en.append(se["correctness"])
                hi.append(sh["correctness"])
        if en:
            report["correctness_hi_vs_en"] = {"n": len(en), "hindi": round(statistics.mean(hi), 4), "english": round(statistics.mean(en), 4),
                                              **paired_bootstrap(hi, en)}
            print("correctness", report["correctness_hi_vs_en"], flush=True)
    (HERE / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
