# Answer quality

Answer quality for the `hybrid_rerank` pipeline on all 54 questions (judge: groq:openai/gpt-oss-120b).

| Metric | Result |
|---|---|
| Groundedness (claims supported by retrieved passages) | 93% (95% CI 88–97%) |
| Citation accuracy (cited passage supports the claim) | 98% |
| Citation coverage (claims with a citation) | 81% |
| Correctness vs reference (48 answerable) | 88% (95% CI 78–95%) |
| Abstains when the answer isn't there (6 unanswerable) | 100% |
| Wrongly declines answerable questions | 4% |

Every claim the judge calls supported must come with a verbatim quote, checked against the passages; 6 claim(s) whose quote could not be found were scored as unsupported.

## Agent vs single-pass RAG

Same 54 questions, same indexes, same judge (groq:openai/gpt-oss-120b); paired bootstrap 95% CIs on the per-question difference (agent − RAG).

| Metric | RAG | Agent | Δ (pts) | 95% CI | |
|---|---|---|---|---|---|
| Correct vs reference (n=48) | 88% | 94% | +6 | -1 to +14 | not significant |
| Claims supported by passages (n=45) | 93% | 90% | -3 | -11 to +4 | not significant |
| Cited passage supports the claim (n=36) | 98% | 99% | +1 | -3 to +4 | not significant |
| Claims with a citation (n=45) | 83% | 92% | +9 | -3 to +22 | not significant |
| Evidence passages retrieved (n=48) | 94% | 97% | +3 | +0 to +7 | not significant |

Correctness by question type (small groups: read the CIs):

| Type | n | RAG | Agent | Δ (pts) | 95% CI |
|---|---|---|---|---|---|
| definition | 13 | 96% | 100% | +4 | +0 to +12 |
| factual | 16 | 88% | 97% | +9 | +0 to +25 |
| multi_hop | 6 | 67% | 100% | +33 | +8 to +67 |
| numeric | 4 | 100% | 88% | -12 | -38 to +0 |
| purpose | 9 | 83% | 78% | -6 | -17 to +0 |

- Correctness changed on 8 questions: agent better on q006, q013, q029, q039, q041, q042; worse on q005, q043.
- Unanswerable questions declined: RAG 6/6, agent 6/6.
