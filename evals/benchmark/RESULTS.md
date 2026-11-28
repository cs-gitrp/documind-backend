# Retrieval ablation

Retrieval ablation on 48 answerable questions over the benchmark corpus (top_k=5, chunks 1024/128). A hit means a top-5 passage contains the question's evidence quote.

| Configuration | Hit@1 | Hit@5 | MRR@5 | Evidence recall@5 | Multi-hop recall@5 | p50 latency |
|---|---|---|---|---|---|---|
| Dense only (FAISS) | 0.46 | 0.83 | 0.62 | 0.80 | 0.75 | 10 ms |
| BM25 only | 0.52 | 0.79 | 0.63 | 0.78 | 0.75 | 6 ms |
| Dense + BM25 → RRF | 0.60 | 0.90 | 0.71 | 0.88 | 0.83 | 17 ms |
| **+ cross-encoder rerank** | 0.88 | 0.98 | 0.92 | 0.94 | 0.67 | 1301 ms |
| + HyDE (rerank on question) | 0.88 | 0.98 | 0.92 | 0.94 | 0.67 | 1310 ms |
| + HyDE (rerank on HyDE text) | 0.67 | 0.85 | 0.74 | 0.84 | 0.75 | 1824 ms |

Latency is retrieval only on a laptop CPU (HyDE's LLM call excluded); the production configuration is in bold.

**Is the difference real?** Paired bootstrap, 95% CI on Hit@1 (10,000 resamples):

| Comparison | Δ Hit@1 | 95% CI | |
|---|---|---|---|
| Dense + BM25 → RRF vs Dense only (FAISS) | +0.15 | [+0.02, +0.27] | significant |
| Dense + BM25 → RRF vs BM25 only | +0.08 | [-0.04, +0.21] | not significant |
| + cross-encoder rerank vs Dense + BM25 → RRF | +0.27 | [+0.15, +0.42] | significant |
| + HyDE (rerank on question) vs + cross-encoder rerank | +0.00 | [+0.00, +0.00] | not significant |
| + HyDE (rerank on HyDE text) vs + cross-encoder rerank | -0.21 | [-0.33, -0.10] | significant |
