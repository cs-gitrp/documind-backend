# Retrieval ablation

Retrieval ablation on 48 answerable questions over the benchmark corpus (top_k=5, chunks 1024/128). A hit means a top-5 passage contains the question's evidence quote.

| Configuration | Hit@1 | Hit@5 | MRR@5 | Evidence recall@5 | Multi-hop recall@5 | p50 latency |
|---|---|---|---|---|---|---|
| Dense only (FAISS) | 0.46 | 0.83 | 0.62 | 0.80 | 0.75 | 5 ms |
| BM25 only | 0.52 | 0.79 | 0.63 | 0.78 | 0.75 | 6 ms |
| Dense + BM25 → RRF | 0.60 | 0.90 | 0.71 | 0.88 | 0.83 | 12 ms |
| **+ cross-encoder rerank** | 0.88 | 0.98 | 0.92 | 0.95 | 0.75 | 905 ms |
| + HyDE (rerank on question) | 0.88 | 0.98 | 0.92 | 0.95 | 0.75 | 917 ms |
| + HyDE (rerank on HyDE text) | 0.65 | 0.83 | 0.72 | 0.81 | 0.67 | 1314 ms |

Latency is retrieval only on a laptop CPU (HyDE's LLM call excluded); the production configuration is in bold.

**Is the difference real?** Paired bootstrap, 95% CI on Hit@1 (10,000 resamples):

| Comparison | Δ Hit@1 | 95% CI | |
|---|---|---|---|
| Dense + BM25 → RRF vs Dense only (FAISS) | +0.15 | [+0.02, +0.27] | significant |
| Dense + BM25 → RRF vs BM25 only | +0.08 | [-0.04, +0.21] | not significant |
| + cross-encoder rerank vs Dense + BM25 → RRF | +0.27 | [+0.15, +0.42] | significant |
| + HyDE (rerank on question) vs + cross-encoder rerank | +0.00 | [+0.00, +0.00] | not significant |
| + HyDE (rerank on HyDE text) vs + cross-encoder rerank | -0.23 | [-0.35, -0.12] | significant |
