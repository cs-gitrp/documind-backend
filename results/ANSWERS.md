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
