"""
Answer-quality eval: are the chat answers grounded, correctly cited, correct,
and do they abstain when the document doesn't contain the answer?

    python -m evals.benchmark.answers --write            # production pipeline
    python -m evals.benchmark.answers --config hybrid     # e.g. without the reranker

For every benchmark question the answer is produced exactly like /api/chat
(production retrieval, the same prompt, the "answer" model chain). One judge
model, pinned for the whole run, then breaks the answer into claims and checks
each claim against the retrieved passages.

Metrics (per question, then averaged with paired-bootstrap 95% CIs):
  groundedness       claims supported by the retrieved passages (partial = 0.5)
  citation accuracy  cited claims whose cited passage actually supports them
  citation coverage  claims that carry at least one [n] citation
  correctness        matches the reference answer (answerable questions only)
  abstention         unanswerable: declined instead of inventing an answer
  false abstention   answerable: declined although the evidence was retrieved

Answers and verdicts are cached in .cache/ so reruns cost nothing and an
interrupted run resumes. Free-tier friendly: the judge waits on rate limits
instead of falling back to another model, which would mix judges.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time

# Pin one judge for consistency unless the caller overrides it.
os.environ.setdefault("GROQ_MODEL_JUDGE", "openai/gpt-oss-120b")
# One provider for the whole run, so answers and verdicts never switch model families mid-eval.
os.environ.setdefault("LLM_PROVIDERS", "groq")

from evals.benchmark import run as bench  # noqa: E402  (sets INDEX_DIR before services import)
from evals.benchmark.corpus_utils import paired_bootstrap  # noqa: E402
from services.claim_check import verify_claims  # noqa: E402,F401  (re-exported for tests)

JUDGE_PROMPT = """You are a strict evaluator of answers produced by a document question-answering system.
Be skeptical: the system often adds plausible details that the passages do not contain.

QUESTION:
{question}

RETRIEVED PASSAGES (the only material the system was allowed to use):
{passages}

SYSTEM ANSWER:
{answer}

REFERENCE ANSWER (written by a human; may be "not stated" if the document lacks the answer):
{reference}

Do the following:
1. Split the SYSTEM ANSWER into its distinct factual claims (ignore filler such as "Here is a summary").
   For each claim give:
   - "text": the claim
   - "cited": passage numbers it cites (from [n] or 【n】 markers; [] if none)
   - "supported":
       "yes"     only if the passages state EVERYTHING in the claim (paraphrase is fine)
       "partial" if the core is in the passages but the claim adds details, examples, causes or
                 qualifiers that the passages do not state
       "no"      if the passages do not support it
   - "evidence": for "yes"/"partial", a VERBATIM quote (5-30 words) copied from the passages that
     supports the claim; "" for "no"
   - "citation_ok": true/false whether a CITED passage contains that support; null if nothing is cited
2. "abstained": true if the system said it cannot find / the document does not contain the answer, else false.
3. "correct": "yes" | "partial" | "no" — does the answer agree with the reference answer?
   If the reference says the information is not stated, "yes" means the system correctly declined.

Return ONLY JSON:
{{"claims": [{{"text": "...", "cited": [1], "supported": "partial", "evidence": "...", "citation_ok": true}}], "abstained": false, "correct": "yes"}}"""

SCORE = {"yes": 1.0, "partial": 0.5, "no": 0.0}


def _key(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:20]


class Cache:
    def __init__(self, name: str) -> None:
        bench.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.path = bench.CACHE_DIR / name
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")


def _complete_patiently(role: str, messages: list[dict], **kw) -> tuple[str, str]:
    """Call the LLM; on total failure (e.g. daily quota) wait and retry a few times."""
    from services.llm_router import AllProvidersFailed, complete

    # Free-tier daily caps are expected on long runs: wait as long as the provider asks
    # (capped at 30 min per wait) and carry on; everything done so far is cached.
    for attempt in range(24):
        try:
            text, served = complete(role, messages, **kw)
            return text, f"{served.provider}:{served.model}"
        except AllProvidersFailed as e:
            wait = min(1800.0, (e.retry_after_s or 20 * (attempt + 1)) + 5)
            print(f"  {role} unavailable ({e}); waiting {wait / 60:.1f} min", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"{role} model unavailable after retries")


def _parse_json(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# Bump when the answering pipeline changes, so cached answers from an older pipeline
# aren't mixed into a new run. v2 = injection-hardened prompts + output guard, ONNX
# embeddings, rerank pairs scored one at a time (30 Nov 2026).
PIPELINE = "v2"


def _fence(q: dict):
    """Deterministic per-question fence: same prompt on every run, so the cache resumes."""
    from services.injection import Fence

    h = hashlib.sha256(f"{PIPELINE}\x1f{q['doc']}\x1f{q['question']}".encode("utf-8")).hexdigest()
    return Fence(nonce=h[:8], canary="dm-" + h[8:20])


def answer(q: dict, config: str, cache: Cache) -> dict:
    from services.injection import guard_output
    from services.llm import build_messages

    if config == "agent":
        key = _key("agent-answer", PIPELINE, q["doc"], q["question"])
        hit = cache.get(key)
        if hit is None:
            from services.graph_agent import answer_for_eval

            for attempt in range(4):
                try:
                    out = answer_for_eval(q["question"], bench.doc_id(q["doc"]))
                    break
                except Exception as e:  # noqa: BLE001 — rate limits surface here; wait and retry
                    print(f"  agent failed ({type(e).__name__}); retrying", flush=True)
                    time.sleep(20 * (attempt + 1))
            else:
                raise RuntimeError("agent unavailable")
            hit = {"text": out["text"], "model": "graph-agent",
                   "chunks": [{"chunk": p["chunk"], "page": p.get("page")} for p in out["passages"]],
                   "steps": out["steps"]}
            if hit["text"]:
                cache.put(key, hit)
        return hit

    # Exactly what chat's RAG mode sends: hardened messages, then the output guard.
    chunks = bench.retrieve(config, q, None)
    fence = _fence(q)
    messages, _ = build_messages(q["question"], chunks, "balanced", fence=fence)
    key = _key("answer", PIPELINE, config, json.dumps(messages, ensure_ascii=False))
    hit = cache.get(key)
    if hit is None:
        text, served = _complete_patiently("answer", messages, temperature=0.2, max_tokens=1500)
        hit = {"text": text, "model": served}
        cache.put(key, hit)
    return {**hit, "text": guard_output(hit["text"], chunks, fence)["text"], "chunks": chunks}


def judge(q: dict, ans: dict, cache: Cache) -> dict:
    passages = "\n\n".join(f"[{i + 1}] (page {c.get('page', '?')}): {c['chunk']}" for i, c in enumerate(ans["chunks"]))
    prompt = JUDGE_PROMPT.format(question=q["question"], passages=passages, answer=ans["text"] or "(empty answer)", reference=q["answer"])
    key = _key("judge", prompt)
    hit = cache.get(key)
    if hit is None or hit.get("verdict") is None:
        verdict, model, raw = None, "", ""
        # Reasoning tokens count against max_tokens, so give each retry more room.
        for budget in (3000, 5000, 8000):
            raw, model = _complete_patiently(
                "judge",
                [{"role": "system", "content": "You are a strict evaluator. Output only valid JSON."}, {"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=budget,
            )
            verdict = _parse_json(raw)
            if verdict and "claims" in verdict:
                break
            verdict = None
        hit = {"verdict": verdict, "model": model}
        if verdict is not None:
            cache.put(key, hit)          # never cache a failure, so reruns retry it
        else:
            hit["raw"] = raw[:2000]      # kept in the report for debugging
    return hit


def evidence_recall(q: dict, chunks: list[dict]) -> float | None:
    """Share of the question's evidence quotes present in the passages the model was given."""
    from services.text_match import contains_evidence

    if not q["evidence"]:
        return None
    return sum(any(contains_evidence(c["chunk"], e) for c in chunks) for e in q["evidence"]) / len(q["evidence"])


def score_one(q: dict, verdict: dict | None) -> dict:
    if not verdict:
        return {"judged": False}
    claims = verdict.get("claims") or []
    answerable = bool(q["evidence"])
    abstained = bool(verdict.get("abstained"))
    out: dict = {"judged": True, "answerable": answerable, "abstained": abstained, "n_claims": len(claims),
                 "downgraded": sum(1 for c in claims if "supported_raw" in c)}
    if claims:
        out["groundedness"] = statistics.mean(SCORE.get(str(c.get("supported", "no")).lower(), 0.0) for c in claims)
        out["citation_coverage"] = statistics.mean(1.0 if c.get("cited") else 0.0 for c in claims)
        cited = [c for c in claims if c.get("cited")]
        if cited:
            out["citation_accuracy"] = statistics.mean(1.0 if c.get("citation_ok") else 0.0 for c in cited)
    if answerable:
        out["correctness"] = SCORE.get(str(verdict.get("correct", "no")).lower(), 0.0)
    return out


def summarize(rows: list[dict]) -> dict:
    def mean_of(key: str, subset: list[dict]) -> float | None:
        vals = [r[key] for r in subset if key in r]
        return round(statistics.mean(vals), 4) if vals else None

    judged = [r for r in rows if r.get("judged")]
    ans = [r for r in judged if r["answerable"]]
    unans = [r for r in judged if not r["answerable"]]
    return {
        "n_judged": len(judged),
        "groundedness": mean_of("groundedness", [r for r in judged if not r["abstained"]]),
        "citation_accuracy": mean_of("citation_accuracy", judged),
        "citation_coverage": mean_of("citation_coverage", [r for r in judged if not r["abstained"]]),
        "correctness": mean_of("correctness", ans),
        "abstention_rate": round(sum(r["abstained"] for r in unans) / len(unans), 4) if unans else None,
        "false_abstention_rate": round(sum(r["abstained"] for r in ans) / len(ans), 4) if ans else None,
        "n_unanswerable": len(unans),
        "claims_downgraded": sum(r.get("downgraded", 0) for r in judged),
        "evidence_recall": mean_of("evidence_recall", judged),
        "multi_hop_evidence_recall": mean_of("evidence_recall", [r for r in judged if r.get("type") == "multi_hop"]),
        "multi_hop_correctness": mean_of("correctness", [r for r in judged if r.get("type") == "multi_hop"]),
        "passages_per_answer": mean_of("n_passages", judged),
        "n_answerable": len(ans),
    }


def run(config: str, limit: int | None = None) -> dict:
    questions = [json.loads(line) for line in (bench.BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        questions = questions[:limit]
    answers_cache, judge_cache = Cache("answers.json"), Cache("judgements.json")
    rows, details = [], []
    for i, q in enumerate(questions, 1):
        ans = answer(q, config, answers_cache)
        j = judge(q, ans, judge_cache)
        if j["verdict"]:
            passages_text = "\n".join(c["chunk"] for c in ans["chunks"])
            j = {**j, "verdict": {**j["verdict"], "claims": verify_claims(j["verdict"].get("claims") or [], passages_text)}}
        s = score_one(q, j["verdict"])
        rec = evidence_recall(q, ans["chunks"])
        if rec is not None:
            s["evidence_recall"] = rec
        s["n_passages"] = len(ans["chunks"])
        rows.append({"id": q["id"], "type": q["type"], **s})
        details.append({
            "id": q["id"], "answer": ans["text"], "answer_model": ans["model"], "judge_model": j["model"],
            "claims": (j["verdict"] or {}).get("claims", []), "abstained": s.get("abstained"),
            "correct": (j["verdict"] or {}).get("correct"),
        })
        print(f"[{i:2d}/{len(questions)}] {q['id']} {q['type']:12s} "
              f"ground={s.get('groundedness', '-')} correct={s.get('correctness', '-')} abstained={s.get('abstained')}", flush=True)

    summary = summarize(rows)
    # 95% CIs (bootstrap of the mean against 0) for the headline rates
    cis = {}
    for key, subset in (("groundedness", [r for r in rows if r.get("judged") and not r["abstained"] and "groundedness" in r]),
                        ("correctness", [r for r in rows if "correctness" in r])):
        vals = [r[key] for r in subset]
        if len(vals) > 1:
            ci = paired_bootstrap(vals, [0.0] * len(vals))
            cis[key] = {"lo": ci["lo"], "hi": ci["hi"]}
    judges = sorted({d["judge_model"] for d in details if d["judge_model"]})
    return {"config": config, "pipeline": PIPELINE, "summary": summary, "ci95": cis, "judge_models": judges,
            "answer_models": sorted({d["answer_model"] for d in details}), "per_question": rows, "details": details}


def to_markdown(rep: dict) -> str:
    s, ci = rep["summary"], rep["ci95"]
    def pct(v):
        return "–" if v is None else f"{v * 100:.0f}%"
    def rng(k):
        return f" (95% CI {ci[k]['lo'] * 100:.0f}–{ci[k]['hi'] * 100:.0f}%)" if k in ci else ""
    return "\n".join([
        f"Answer quality for the `{rep['config']}` pipeline on all {s['n_judged']} questions "
        f"(judge: {', '.join(rep['judge_models'])}).",
        "",
        "| Metric | Result |",
        "|---|---|",
        f"| Groundedness (claims supported by retrieved passages) | {pct(s['groundedness'])}{rng('groundedness')} |",
        f"| Citation accuracy (cited passage supports the claim) | {pct(s['citation_accuracy'])} |",
        f"| Citation coverage (claims with a citation) | {pct(s['citation_coverage'])} |",
        f"| Correctness vs reference ({s['n_answerable']} answerable) | {pct(s['correctness'])}{rng('correctness')} |",
        f"| Abstains when the answer isn't there ({s['n_unanswerable']} unanswerable) | {pct(s['abstention_rate'])} |",
        f"| Wrongly declines answerable questions | {pct(s['false_abstention_rate'])} |",
        "",
        "Every claim the judge calls supported must come with a verbatim quote, checked against the passages; "
        f"{s.get('claims_downgraded', 0)} claim(s) whose quote could not be found were scored as unsupported.",
    ]) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=bench.PRODUCTION_CONFIG, choices=[c for c, (_, llm) in bench.CONFIGS.items() if not llm] + ["agent"])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    args = ap.parse_args()

    bench.build_indexes()
    rep = run(args.config, args.limit)
    print()
    print(to_markdown(rep))
    if args.write:
        name = "answers.json" if args.config == bench.PRODUCTION_CONFIG else f"answers-{args.config}.json"
        (bench.BENCH / name).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
        if args.config == bench.PRODUCTION_CONFIG:
            (bench.BENCH / "ANSWERS.md").write_text("# Answer quality\n\n" + to_markdown(rep), encoding="utf-8")
        print(f"wrote evals/benchmark/{name}")


if __name__ == "__main__":
    sys.exit(main())
