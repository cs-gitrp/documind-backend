# Retrieval ablation

Retrieval ablation on 48 answerable questions over the benchmark corpus (top_k=5, chunks 1024/128). A hit means a top-5 passage contains the question's evidence quote.

| Configuration | Hit@1 | Hit@5 | MRR@5 | Evidence recall@5 | Multi-hop recall@5 | p50 latency |
|---|---|---|---|---|---|---|
| Dense only (FAISS) | 0.46 | 0.83 | 0.62 | 0.80 | 0.75 | 9 ms |
| BM25 only | 0.52 | 0.79 | 0.63 | 0.78 | 0.75 | 6 ms |
| Dense + BM25 → RRF | 0.60 | 0.90 | 0.71 | 0.88 | 0.83 | 17 ms |
| **+ cross-encoder rerank** | 0.88 | 0.98 | 0.92 | 0.94 | 0.67 | 1323 ms |
| + HyDE (rerank on question) | 0.88 | 0.98 | 0.92 | 0.94 | 0.67 | 1295 ms |
| + HyDE (rerank on HyDE text) | 0.67 | 0.85 | 0.74 | 0.84 | 0.75 | 1786 ms |

Latency is retrieval only on a laptop CPU (HyDE's LLM call excluded); the production configuration is in bold.
