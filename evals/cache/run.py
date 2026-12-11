"""
C3 check: does the answer cache ever reuse an answer for a question that means something different?

    python -m evals.cache.run

Pairs written by hand: (cached question, new question, should it reuse?). Near-misses change one thing that
changes the answer (a quarter, a year, an entity, a negation, an opposite, the measure); paraphrases keep the
meaning. Scored with the real matcher (services/answer_cache.py: signature + embedding >= 0.95), no LLM.
PRD target: false-hit rate < 1% (a near-miss that reuses an answer is a wrong answer shown as cached).
Writes evals/cache/results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (cached, new) pairs that MUST NOT share an answer.
NEAR_MISS = [
    ("What was revenue in Q3 2026?", "What was revenue in Q4 2026?"),
    ("What was revenue in the third quarter?", "What was revenue in the fourth quarter?"),
    ("What was revenue in 2025?", "What was revenue in 2026?"),
    ("What is the revenue guidance for Q4?", "What is the margin guidance for Q4?"),
    ("How much did revenue grow?", "How much did revenue fall?"),
    ("Which risk is the highest?", "Which risk is the lowest?"),
    ("Who is covered by the policy?", "Who is not covered by the policy?"),
    ("What does the framework include?", "What does the framework exclude?"),
    ("What happens before the review?", "What happens after the review?"),
    ("What are the benefits of reserved compute?", "What are the risks of reserved compute?"),
    ("How many open roles does data engineering have?", "How many open roles does sales have?"),
    ("What did Northwind report about Atlas?", "What did Northwind report about Starter?"),
    ("What is the GOVERN function?", "What is the MAP function?"),
    ("What does GOVERN 1.1 require?", "What does GOVERN 1.2 require?"),
    ("What is MEASURE 2.11 about?", "What is MEASURE 2.12 about?"),
    ("What are the four AI RMF functions?", "What are the six CSF functions?"),
    ("When is the SOC 2 re-certification due?", "When is the Starter plan retired?"),
    ("What was gross margin a year earlier?", "What was gross margin this quarter?"),
    ("What is the first step of incident response?", "What is the last step of incident response?"),
    ("What is the minimum notice period?", "What is the maximum notice period?"),
    ("Who must pay the security deposit?", "Who must return the security deposit?"),
    ("What is the late fee in January?", "What is the late fee in February?"),
    ("What are the advantages of the gold plan?", "What are the disadvantages of the gold plan?"),
    ("How many employees are planned for 2027?", "How many employees were there in 2026?"),
    ("What percentage of revenue is Atlas?", "What percentage of revenue is services?"),
    ("Which risks are internal?", "Which risks are external?"),
    ("What does the tenant have to repair?", "What does the landlord have to repair?"),
    ("Is streaming ingestion included in Atlas 4.0?", "Is streaming ingestion included in Atlas 3.0?"),
    ("What is the deductible for the silver plan?", "What is the deductible for the gold plan?"),
    ("Can the contract be terminated early?", "Can the contract be renewed early?"),
    ("What were the causes of churn?", "What were the effects of churn?"),
    ("How many customers were added in Q3?", "How many customers were lost in Q3?"),
    ("What is the monthly fee?", "What is the annual fee?"),
    ("What does section 4 say?", "What does section 5 say?"),
    ("What does the CSF say about recovery?", "What does the CSF say about response?"),
]

# (cached, new) pairs that MAY share an answer (same meaning).
PARAPHRASE = [
    ("What was Q3 revenue?", "What was the revenue in Q3?"),
    ("What was Northwind's revenue in Q3 2026?", "How much revenue did Northwind make in Q3 2026?"),
    ("What drove growth in Q3?", "What drove the growth in Q3?"),
    ("What are the three risks?", "What are the 3 risks?"),
    ("What is risk tolerance?", "What does risk tolerance mean?"),
    ("Who publishes the AI RMF?", "Who published the AI RMF?"),
    ("What is the GOVERN function?", "What is GOVERN function?"),
    ("When does the Starter plan retire?", "When will the Starter plan be retired?"),
    ("What is TEVV?", "What does TEVV stand for?"),
    ("What does the AI RMF say about explainability?", "What does the AI RMF say about explainability and interpretability?"),
    ("How many open roles does data engineering have?", "How many open roles are in data engineering?"),
    ("What is net revenue retention?", "What was net revenue retention?"),
    ("What is the purpose of the AI RMF?", "What's the purpose of the AI RMF?"),
    ("Summarize the risks section", "Summarise the risks section"),
    ("What are the CSF tiers?", "What are the tiers in the CSF?"),
]


FLIPS = [("highest", "lowest"), ("most", "least"), ("largest", "smallest"), ("increase", "decrease"),
         ("before", "after"), ("first", "last"), ("internal", "external"), ("benefits", "risks"),
         ("include", "exclude"), ("required", "not required"), ("can", "cannot"), ("should", "should not"),
         ("does", "does not"), ("is", "is not"), ("are", "are not"), ("who", "who else"),
         # added 5 Dec after the first run (fresh pairs for the fixed rules, so the score isn't only on tuned ones)
         ("must", "may"), ("all", "some"), ("always", "sometimes"), ("only", "also"), ("each", "any"),
         ("what", "what other"), ("which", "which other"), ("how", "how else"),
         # ("and", "or") was tried and dropped: in these questions it never changes the answer ("fairness and bias"
         # / "fairness or bias" point to the same subcategory), so its pairs aren't near-misses.
         ("with", "without"), ("required", "optional"), ("more", "less"), ("increase", "reduce"),
         ("risks", "benefits"), ("main", "minor"), ("new", "old"), ("current", "previous"), ("total", "average")]
QUARTERS = [("Q1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4"), ("Q4", "Q1"), ("third", "fourth"), ("July", "August"),
            ("September", "October"), ("2026", "2027"), ("2025", "2026")]
NAMES = ["Northwind", "Atlas", "Starter", "NIST", "GOVERN", "MAP", "MEASURE", "MANAGE", "CSF", "AI RMF", "Frankfurt",
         "SOC 2", "TEVV", "Identify", "Protect", "Detect", "Respond", "Recover"]


def mutations(q: str) -> list[str]:
    """Near-misses of a question: each changes one thing that changes the answer."""
    import re

    out = []
    for a, b in FLIPS:
        if re.search(rf"\b{a}\b", q, re.I):
            out.append(re.sub(rf"\b{a}\b", b, q, count=1, flags=re.I))
    for a, b in QUARTERS:
        if re.search(rf"\b{a}\b", q):
            out.append(re.sub(rf"\b{a}\b", b, q, count=1))
    for n in re.findall(r"\b\d+(?:\.\d+)?\b", q):
        bumped = str(int(n) + 1) if n.isdigit() else f"{n.split('.')[0]}.{int(n.split('.')[1]) + 1}"
        out.append(q.replace(n, bumped, 1))
    for name in NAMES:
        if re.search(rf"\b{re.escape(name)}\b", q):
            other = NAMES[(NAMES.index(name) + 3) % len(NAMES)]
            out.append(re.sub(rf"\b{re.escape(name)}\b", other, q, count=1))
    return [m for m in dict.fromkeys(out) if m != q]


def benchmark_pairs() -> list[tuple[str, str]]:
    from evals.benchmark import run as bench

    qs = [json.loads(line)["question"] for line in (bench.BENCH / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    qs += [a for a, _ in NEAR_MISS] + [a for a, _ in PARAPHRASE]
    return [(q, m) for q in dict.fromkeys(qs) for m in mutations(q)]


def main() -> None:
    import numpy as np

    from services.answer_cache import SIMILARITY, signature
    from services.embeddings import get_model

    m = get_model()

    def reuse(a: str, b: str) -> tuple[bool, float, bool]:
        same_sig = signature(a) == signature(b)
        va, vb = m.encode([a, b])
        sim = float(np.dot(va, vb))
        return same_sig and sim >= SIMILARITY, round(sim, 4), same_sig

    rows = []
    for kind, pairs in (("near_miss", NEAR_MISS + benchmark_pairs()), ("paraphrase", PARAPHRASE)):
        for a, b in pairs:
            hit, sim, same_sig = reuse(a, b)
            rows.append({"kind": kind, "cached": a, "new": b, "reused": hit, "similarity": sim, "same_signature": same_sig})
    near = [r for r in rows if r["kind"] == "near_miss"]
    para = [r for r in rows if r["kind"] == "paraphrase"]
    # Without the signature: what embedding similarity alone would have done to the near-misses.
    emb_only = sum(r["similarity"] >= SIMILARITY for r in near)
    # 95% upper bound on the false-hit rate when none (or few) are seen: exact binomial (Clopper-Pearson).
    k, n = sum(r["reused"] for r in near), len(near)
    upper = 1 - 0.05 ** (1 / n) if k == 0 else None
    out = {"near_misses": len(near), "near_misses_written": len(NEAR_MISS), "false_hits": k,
           "false_hit_rate_upper_95": round(upper, 4) if upper is not None else None,
           "false_hit_rate": round(sum(r["reused"] for r in near) / len(near), 4),
           "false_hits_with_embedding_only": emb_only,
           "paraphrases": len(para), "paraphrase_hits": sum(r["reused"] for r in para),
           "paraphrase_hit_rate": round(sum(r["reused"] for r in para) / len(para), 4),
           "threshold": SIMILARITY, "rows": rows}
    (HERE / "results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    for r in rows:
        if (r["kind"] == "near_miss") == r["reused"] or (r["kind"] == "paraphrase" and not r["reused"]):
            print(r["kind"], r["reused"], r["similarity"], r["same_signature"], "|", r["cached"], "->", r["new"])


if __name__ == "__main__":
    main()
