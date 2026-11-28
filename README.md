# DocuMind AI — Backend

The backend for **DocuMind AI**, a production-grade Retrieval-Augmented Generation (RAG) platform that turns PDF, DOCX, and TXT documents into a searchable, conversational knowledge base.

This is the FastAPI service handling document ingestion, hybrid vector retrieval, LLM-grounded chat, agentic tool use, and a full RAG evaluation framework.

**Frontend repo:** [github.com/cs-gitrp/documind-ai](https://github.com/cs-gitrp/documind-ai)

---

## What makes this different from a standard RAG tutorial

Most RAG projects: upload PDF → chunk → FAISS cosine search → LLM. That's one step.

This backend implements a full retrieval stack, and measures every stage on a public 54-question benchmark:

| Metric (production pipeline) | Score |
|---|---|
| Top passage correct (Hit@1) | **0.88** (0.60 without the reranker) |
| Evidence in top 5 (Hit@5) | **0.98** |
| Mean Reciprocal Rank (MRR@5) | **0.92** |

Full ablation, method and findings: **Evaluation Results** below.

---

## How it works

### v2 Retrieval Pipeline (4 stages)

```
User Query
    │
    ├── HyDE Query Rewriting
    │   └── LLM generates a hypothetical answer passage
    │       Embed that instead of the raw question
    │
    ├── Stage 1: BM25 Sparse Retrieval     (top-20 by keyword match)
    │
    ├── Stage 2: FAISS Dense Retrieval     (top-20 by vector similarity)
    │
    ├── Stage 3: RRF Fusion                (Reciprocal Rank Fusion, k=60)
    │   └── Rewards chunks appearing in both ranked lists
    │
    └── Stage 4: FlashRank Reranker        (cross-encoder, runs locally)
        └── ms-marco-MiniLM-L-12-v2 → final top-5
```

Replaces naive `FAISS IndexFlatL2` cosine search with an ensemble that catches what each individual retriever misses.

### Agentic Mode

In addition to standard RAG, the chat endpoint supports an agent mode where the LLM drives a tool-calling loop:

```
User Question
    ↓
LLM + Tool Definitions → tool-calling API (via the provider router)
    ↓
Tool executes → result appended to context
    ↓
Repeat until no more tool calls (tools are switched off after 3 turns)
    ↓
Final answer, streamed token by token, with the retrieved passages returned as sources
```

### Evaluation Framework

Every pipeline change is measured, not guessed:

```
Golden sets (Q&A pairs auto-generated from document chunks; currently 35 questions across 4 docs)
    ↓
Retrieval Eval  → Hit@k, MRR per question
    ↓
Faithfulness Eval → LLM judge compares each answer with the reference answer
    ↓
Results logged to MLflow + saved to evals/results/
    ↓
CI regression gate: planned (needs a sample document committed to the repo)
```

---

## Architecture

```mermaid
flowchart TD
    A[Client uploads PDF / DOCX / TXT] --> B[FastAPI: /api/documents/upload]
    B --> C[Background Task: Ingestion]
    C --> D[Chunking — configurable size & overlap]
    D --> E[sentence-transformers — all-MiniLM-L6-v2]
    E --> F[FAISS Index — one per document]
    F --> G[(SQLite — Document metadata)]

    H[Client sends a question] --> I[FastAPI: /api/chat/]
    I --> MODE{mode?}

    MODE -->|rag| QR[Query Rewriting]
    QR --> QR1[HyDE — embed hypothetical answer]
    QR --> QR2[Multi-Query Expansion — 3 phrasings]
    QR1 --> RET
    QR2 --> RET

    RET[Hybrid Retrieval] --> BM25[BM25 Sparse — rank-bm25]
    RET --> DENSE[Dense FAISS Search]
    BM25 --> RRF[RRF Fusion — k=60]
    DENSE --> RRF
    RRF --> RERANK[FlashRank Cross-Encoder Rerank]
    RERANK --> PROMPT[Build Grounded Prompt]
    PROMPT --> LLM[LLM router: Groq, then Gemini or OpenRouter fallback]
    LLM --> STREAM[Streamed Response + Sources]

    MODE -->|agent| AGENT[Agentic Loop]
    AGENT --> T1[search_document]
    AGENT --> T2[search_all_documents]
    AGENT --> T3[calculate]
    AGENT --> T4[extract_metadata]
    AGENT --> T5[summarize_section]
    T1 & T2 & T3 & T4 & T5 --> AGENT
    AGENT --> STREAM

    EVAL[POST /api/eval/run] --> GS[Generate Golden Set]
    GS --> REVAL[Retrieval Eval — Hit@k, MRR]
    REVAL --> FEVAL[Faithfulness Eval — LLM-as-judge]
    FEVAL --> MFLOW[MLflow Experiment Tracking]
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Framework | FastAPI (Python 3.11) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Dense Retrieval | FAISS (one index per document) |
| Sparse Retrieval | rank-bm25 (BM25Okapi) |
| Reranking | FlashRank `ms-marco-MiniLM-L-12-v2` (local, no API key) |
| LLM Inference | Provider router over OpenAI-compatible APIs: Groq (primary), Gemini and OpenRouter as free fallbacks |
| Query Rewriting | HyDE + multi-query expansion |
| Agent Tools | OpenAI-format tool calling |
| Evaluation | Custom golden set + LLM-as-judge |
| Experiment Tracking | MLflow |
| Database | SQLite (SQLAlchemy) |
| Containerisation | Docker (multi-stage build) |
| Orchestration | docker-compose (FastAPI, optional PostgreSQL) |
| CI | GitHub Actions (ruff + pytest) |
| Deployment | Render (live); migration to GCP planned |

---

## API Overview

### Core

| Endpoint | Method | Description |
|---|---|---|
| `/api/documents/upload` | POST | Upload and begin ingesting a document |
| `/api/documents/` | GET | List documents |
| `/api/documents/{id}` | PATCH | Rename a document |
| `/api/documents/{id}` | DELETE | Delete a document and its index |
| `/api/documents/{id}/download` | GET | Download or preview a document |
| `/api/chat/` | POST | Send a message — stream a grounded response (`mode: "rag"` or `"agent"`) |
| `/api/chat/sessions` | GET | List chat sessions |
| `/api/chat/sessions/{id}` | GET | Full message history for a session |
| `/api/chat/sessions/{id}` | DELETE | Delete a chat session |
| `/api/settings/` | GET / PUT | Get or update RAG retrieval settings |
| `/api/settings/storage-stats` | GET | Current storage usage |
| `/api/settings/storage` | DELETE | Clear all documents and indexes |
| `/api/search/` | GET | Search across documents and conversations |

### Evaluation

| Endpoint | Method | Description |
|---|---|---|
| `/api/eval/golden-set` | POST | Generate or regenerate a Q&A golden set for a document |
| `/api/eval/run` | POST | Run full retrieval + faithfulness evaluation (background task) |
| `/api/eval/status/{doc_id}` | GET | Poll evaluation status |
| `/api/eval/results/{doc_id}` | GET | Fetch latest evaluation results (Hit@k, MRR, faithfulness) |
| `/api/eval/golden-set/{doc_id}` | GET | Inspect the golden Q&A set |

---

## Chat API — mode parameter

```json
POST /api/chat/
{
  "query": "What is the main finding of this study?",
  "document_id": "your-doc-id",
  "mode": "rag",
  "use_hyde": true,
  "use_multi_query": false
}
```

- `mode: "rag"` — hybrid retrieval + reranking + grounded answer (default)
- `mode: "agent"` — agentic loop with tool calling; LLM decides when to search and what to compute
- `use_hyde` — enable HyDE query rewriting (recommended on, default true)
- `use_multi_query` — enable multi-query expansion; higher recall, slower (default false)

Response sources now include `rrf_score` and `rerank_score` per chunk for transparency.

---

## Agent Tools

| Tool | Description |
|---|---|
| `search_document` | Hybrid retrieval (with HyDE) on a specific document |
| `search_all_documents` | Cross-document search across all indexed files |
| `calculate` | Sandboxed Python math evaluator (blocks `exec`, `import`, `os`, `sys`) |
| `extract_metadata` | Returns page count and chunk count for a document |
| `summarize_section` | Returns all chunks from a given page range |

---

## Evaluation Results

### Retrieval ablation benchmark

A fixed, public benchmark in [`evals/benchmark/`](evals/benchmark/): 54 questions (definition, factual,
purpose, numeric, multi-hop, and 6 unanswerable) over two public-domain NIST publications and one
fictional report, about 230 passages. Relevance is judged by **evidence quotes**, not chunk IDs, so the
results stay valid when chunking changes. Indexes are built by the app's own ingestion, and every
comparison carries a **paired bootstrap 95% confidence interval**, so small differences aren't over-read.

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

**Tuning sweeps** (`python -m evals.benchmark.sweep`, Hit@1 vs production, 95% CI):

| Setting | Hit@1 | Latency p50 | Δ vs production |
|---|---|---|---|
| 512-char chunks | 0.90 | 0.7 s | +0.02, not significant |
| **1024-char chunks (production)** | 0.88 | 1.3 s | baseline |
| 1536-char chunks | 0.75 | 2.1 s | −0.13, not significant (borderline) |
| Rerank top 10 | 0.85 | 0.7 s | −0.02, not significant |
| Rerank top 40 | 0.88 | 2.8 s | +0.00 |

**What the numbers changed:**
- The cross-encoder reranker is the largest real effect: Hit@1 +0.27 (95% CI +0.15 to +0.42), at ~1.3 s per query on CPU.
- Chat used to rerank on the HyDE draft instead of the user's question, a significant drop in Hit@1 (−0.21, CI −0.33 to −0.10).
  Fixed: reranking always uses the question, and HyDE is now off by default (no measurable gain, one LLM call saved).
- Hybrid search beats dense-only significantly (+0.15); against BM25-only the gain (+0.08) is within noise on 48 questions.
- Reranker cost tracks how much text it re-scores: 512-char chunks halve latency with no significant change in Hit@1,
  and a larger pool adds cost without gain. 1024 stays the default until a larger benchmark confirms the trade-off.
- Multi-hop recall drops with reranking (0.83 → 0.67, n=6): the next target for the agent.

Reproduce: `python -m evals.benchmark.run --write` (add `--no-llm` to skip HyDE). CI runs it on every push
and fails the build below set thresholds. The frontend's **Benchmarks** page renders these results
from `GET /api/eval/benchmark`.

### Earlier single-document eval

An earlier 11-question golden set on one research paper (gold chunk IDs, reference-based LLM judge)
reported Hit@5 1.00, MRR 0.95 and faithfulness 0.77. It is kept in `evals/golden/` for history; the
benchmark above replaces it as the reference.

---

## Project Structure

```
documind-backend/
├── routers/
│   ├── chat.py           # Chat, sessions, streaming — RAG and agent modes
│   ├── documents.py      # Upload, list, rename, delete, download
│   ├── eval.py           # Evaluation endpoints (golden set, run, results)
│   ├── search.py         # Cross-document/conversation search
│   └── settings.py       # RAG parameter tuning, storage management
├── services/
│   ├── ingestion.py      # Document parsing & chunking
│   ├── embeddings.py     # Sentence-transformer singleton (lazy-loaded)
│   ├── retrieval.py      # Hybrid BM25 + FAISS + RRF + FlashRank reranker
│   ├── query_rewriter.py # HyDE + multi-query expansion
│   ├── agent.py          # Agentic tool-calling loop (5 tools), real token streaming
│   ├── calculator.py     # AST-based safe math for the calculate tool (no eval)
│   ├── llm_router.py     # Provider router: per-role model chains, failover on 429/5xx
│   ├── llm.py            # Prompt building & answer streaming
│   └── experiment_tracker.py  # MLflow run logging
├── evals/
│   ├── eval_pipeline.py  # Golden set generation, Hit@k, MRR, faithfulness
│   ├── golden/           # Per-document Q&A golden sets (JSON)
│   └── results/          # Per-document eval results (JSON)
├── tests/
│   ├── test_retrieval.py     # RRF, BM25, eval logic
│   ├── test_calculator.py    # AST calculator: allowed and blocked expressions
│   ├── test_agent_loop.py    # agent streaming, tools, sources (fake LLM)
│   ├── test_llm_router.py    # provider order, overrides, failover
│   └── test_chat_sessions.py # session ownership checks
├── models/
│   └── database.py       # SQLAlchemy models
├── data/                 # Uploaded files & FAISS indexes (gitignored)
├── .github/
│   └── workflows/
│       └── ci.yml        # Lint (ruff) → unit tests (pytest)
├── Dockerfile            # Multi-stage build, non-root user, model pre-downloaded
├── docker-compose.yml    # FastAPI, optional PostgreSQL
├── config.py
├── main.py
├── requirements.txt      # runtime deps (direct imports only, pinned)
├── requirements-dev.txt  # + pinned pytest, ruff, httpx
└── requirements-eval.txt # + MLflow (optional)
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- A free Groq API key ([console.groq.com](https://console.groq.com)), no card needed. Optional free fallbacks: Gemini, OpenRouter (see `.env.example`)
- Docker (optional, for containerised run)

### Local Installation

```bash
git clone https://github.com/cs-gitrp/documind-backend.git
cd documind-backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
DATABASE_URL=sqlite:///./data/documind.db
```

### Run locally

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API: `http://127.0.0.1:8000` | Docs: `http://127.0.0.1:8000/docs`

### Run with Docker

```bash
docker build -t documind-backend .
docker run -p 8000:8000 -e GROQ_API_KEY=your_key documind-backend
```

### Run with docker compose

```bash
docker compose up --build                      # backend (SQLite)
docker compose --profile postgres up --build   # backend + PostgreSQL
```

The frontend runs separately from its own repo (`npm run dev`).

### Lint and unit tests

```bash
pip install -r requirements-dev.txt   # adds pinned pytest + ruff, same as CI
ruff check .
pytest tests/ -v
```

Unit tests need no Groq key and make no network calls.

### Run evaluation

```bash
# Generate golden set and run eval via API (Swagger at /docs)
POST /api/eval/golden-set   { "doc_id": "...", "n_questions": 20 }
POST /api/eval/run          { "doc_id": "...", "top_k": 5 }
GET  /api/eval/results/{doc_id}

# Or CLI
python evals/eval_pipeline.py --doc_id <id> --generate_golden --n_questions 20
```

### View MLflow experiment runs

MLflow is optional and not in the base requirements (it's large). Without it, evals still run and logging is skipped.

```bash
pip install -r requirements-eval.txt
mlflow ui
# Open http://localhost:5000 to compare Hit@k and faithfulness across runs
```

---

## CI Pipeline

```
Push to main or dev, or a PR to main
    ↓
Lint: ruff check . (uses .ruff.toml and the ruff pinned in requirements-dev.txt)
    ↓
Unit tests: pytest (no API key needed)
```

The API is hosted on Render. Planned next: migrate hosting to GCP, and add an eval regression gate
(Hit@5 and faithfulness thresholds) that runs against a sample document
committed to the repo.

---

## Design Decisions

- **Hybrid retrieval over pure dense** — BM25 catches exact keyword matches that dense embeddings miss (acronyms, model names, numbers). RRF fusion ensures chunks ranking well in both systems surface first.
- **Local reranker** — FlashRank runs a cross-encoder on-device with no API key. Reranking after RRF fusion gives a second pass with a model that jointly scores query+passage rather than comparing embeddings independently.
- **HyDE by default** — embedding a hypothetical answer passage instead of the raw question moves the query vector into "answer space," improving recall especially for definition and factoid questions.
- **LLM-as-judge faithfulness** — using a larger judge model (different from the generation model) to evaluate answers provides a signal that's independent of the generator's own tendencies.
- **Regression gate in CI** — eval metrics are enforced as hard thresholds in the pipeline so retrieval quality can't silently degrade across commits.
- **Per-browser data isolation** — documents and sessions scoped to `X-Client-Id` header without requiring full auth.
- **Lazy model loading** — embedding model loads as a singleton on first use to stay within memory limits on smaller instances.

---

## License

This project is for educational and portfolio purposes.

## Author

**Chandan Singh**
[LinkedIn](https://www.linkedin.com/in/chandan-singh-a23563304/) · [GitHub](https://github.com/cs-gitrp)
