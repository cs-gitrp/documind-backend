<div align="center">

# DocuMind

**Ask your documents anything. Every answer cites its source, and every claim is checked.**

[![Live app](https://img.shields.io/badge/live_app-documind-1d1c1a?style=flat-square)](https://documind-ai-ashy-ten.vercel.app)
[![API](https://img.shields.io/badge/API-Hugging_Face_Space-f5d76e?style=flat-square)](https://cs-hug-documind.hf.space/docs)
[![CI](https://github.com/cs-gitrp/documind-backend/actions/workflows/ci.yml/badge.svg)](https://github.com/cs-gitrp/documind-backend/actions/workflows/ci.yml)
[![Case study](https://img.shields.io/badge/read-the_case_study-e2552b?style=flat-square)](docs/CASE_STUDY.md)

</div>

<img src="docs/media/tour-1.webp" alt="The story, in one scroll: how a question becomes a checked answer" width="100%">

<p align="center"><sub>The story, in one scroll: the home page plays how a question becomes a checked answer. The rest of the tour is <a href="#the-tour">below</a>.</sub></p>

This is the **backend**: FastAPI with hybrid retrieval, a LangGraph agent, an MCP server, prompt-injection
defense, tracing and the evaluation suite. The web app is in [documind-ai](https://github.com/cs-gitrp/documind-ai).
**[Read the case study →](docs/CASE_STUDY.md)** for what was measured and what it changed.

## Highlights

- **Measured, not guessed.** A public 54-question benchmark with paired-bootstrap 95% confidence intervals on
  every comparison. Production retrieval: **Hit@1 0.88 · Hit@5 0.98 · MRR 0.92**. The ablation found a real bug
  (reranking on the HyDE draft cost −0.23 Hit@1) and corrected an overclaim (hybrid vs BM25 is within noise).
- **Answers that are checked, not just generated.** Claim-level judging where every accepted claim must quote its
  passage word for word: **88% correct, 93% of claims grounded, 6/6 unanswerable questions declined.**
- **An agent that earns its cost where it matters.** LangGraph plan → retrieve → grade → rewrite → answer →
  verify. Multi-hop correctness **67% → 100%** (+33 pts, 95% CI +8..+67); elsewhere within noise, so RAG stays
  the default.
- **Prompt-injection defense, red-teamed.** Detection, fenced prompts and an output guard cut attack success
  **38% → 17%** with no loss in answer quality; residual attacks are reported, not hidden.
- **MCP server.** Your library inside Claude, Cursor or VS Code: search, ask, and `verify_answer` to fact-check
  any model's draft. Elicitation, progress, both protocol versions.
- **Production on free tiers.** Langfuse tracing with quality scores, LLM failover across Groq, Gemini and
  OpenRouter, data mirrored across restarts, daily fair-use limits, CI-gated deploys. Profiling cut retrieval
  from **9.5 s to 0.9 s** (thread pools vs the container's real CPU quota) and memory by half (ONNX, no PyTorch).

## The tour

Every frame is the real app on real documents, recorded at 1920 × 1080 and shown at 1280 wide, 20 frames a second, played at 1.5×; waits for an answer are sped up further. Each chapter plays by itself and starts again at the end.

### 2 · Your library, and <i>asking it</i>

The shelf, the covers and the list; a lease opened and asked, each sentence tied to its passage; the tools; then a question across everything.

<img src="docs/media/tour-2.webp" alt="Your library, and asking it: the shelf, a lease asked and cited, the tools, a question across everything" width="100%">

### 3 · Compare, collect, <i>keep</i>

Two leases side by side, a collection and its map, the notebook and the history.

<img src="docs/media/tour-3.webp" alt="Compare, collect, keep: two leases side by side, a collection and its map, the notebook and the history" width="100%">

### 4 · Beside every page, plugged into <i>your apps</i>

The browser extension's page, and the switchboard of connectors.

<img src="docs/media/tour-4.webp" alt="Beside every page, plugged into your apps: the extension and the connectors" width="100%">

### 5 · Measured, and <i>taken apart</i>

Benchmarks, the workshop manual, the trained models, settings and search.

<img src="docs/media/tour-5.webp" alt="Measured, and taken apart: benchmarks, the workshop manual, the trained models, settings and search" width="100%">

## See it

<sub>Full HD, dark theme. Click a picture for full size.</sub>

<table>
  <tr>
    <td width="50%" valign="top"><a href="docs/media/home.png"><img src="docs/media/home.png" alt="Home: ask your files anything, and see the exact line"></a><br><sub>Home: ask your files anything, and see the exact line</sub></td>
    <td width="50%" valign="top"><a href="docs/media/library.png"><img src="docs/media/library.png" alt="The library as a shelf: each book opens to its real first page"></a><br><sub>The library as a shelf: each book opens to its real first page</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/media/answer.png"><img src="docs/media/answer.png" alt="An answer, with a line from the sentence to the passage it came from"></a><br><sub>An answer, with a line from the sentence to the passage it came from</sub></td>
    <td width="50%" valign="top"><a href="docs/media/compare.png"><img src="docs/media/compare.png" alt="Two versions side by side, every difference cited"></a><br><sub>Two versions side by side, every difference cited</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/media/collections.png"><img src="docs/media/collections.png" alt="Folders you can ask as one, and share with a team"></a><br><sub>Folders you can ask as one, and share with a team</sub></td>
    <td width="50%" valign="top"><a href="docs/media/notebook.png"><img src="docs/media/notebook.png" alt="Pin what matters, then have it written up as a cited report"></a><br><sub>Pin what matters, then have it written up as a cited report</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/media/connectors.png"><img src="docs/media/connectors.png" alt="Plug your apps in by their cords"></a><br><sub>Plug your apps in by their cords</sub></td>
    <td width="50%" valign="top"><a href="docs/media/extension.png"><img src="docs/media/extension.png" alt="The browser extension, beside any page"></a><br><sub>The browser extension, beside any page</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/media/benchmarks.png"><img src="docs/media/benchmarks.png" alt="Every benchmark question is a page; the yellow line is where the right passage came"></a><br><sub>Every benchmark question is a page; the yellow line is where the right passage came</sub></td>
    <td width="50%" valign="top"><a href="docs/media/inside.png"><img src="docs/media/inside.png" alt="How it works, taken apart and measured"></a><br><sub>How it works, taken apart and measured</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/media/models.png"><img src="docs/media/models.png" alt="The small models DocuMind trained, against what they replaced"></a><br><sub>The small models DocuMind trained, against what they replaced</sub></td>
    <td width="50%" valign="top"><a href="docs/media/history.png"><img src="docs/media/history.png" alt="Every conversation by day"></a><br><sub>Every conversation by day</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/media/picture.png"><img src="docs/media/picture.png" alt="Ask for a picture: drawn for you, and labelled as an AI illustration"></a><br><sub>Ask for a picture: drawn for you, and labelled as an AI illustration</sub></td>
    <td width="50%" valign="top"><a href="docs/media/page-picture.png"><img src="docs/media/page-picture.png" alt="An explainer opens with a picture under its title; every fact below is checked"></a><br><sub>An explainer opens with a picture under its title; every fact below is checked</sub></td>
  </tr>
</table>

## Architecture

<img src="docs/media/architecture.svg" alt="DocuMind architecture: web app and AI assistants call a FastAPI backend with injection defense, hybrid retrieval, a LangGraph agent, an LLM router, storage mirrored to a private dataset, Langfuse tracing and CI-gated deploys" width="100%">

---

## How it works

### Retrieval pipeline (4 stages)

```
User Query
    │
    ├── (optional) HyDE: embed a hypothetical answer for the dense search; off by default,
    │   because the benchmark showed no gain. Reranking always scores the user's question.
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

### Agent mode (LangGraph)

`mode: "agent"` runs a [LangGraph](https://langchain-ai.github.io/langgraph/) state machine
([`services/graph_agent.py`](services/graph_agent.py)) instead of a single retrieve-then-answer pass:

```
plan ──► retrieve ──► grade ──► answer ──► verify
            ▲           │
            └─ rewrite ◄┘  (once, only for sub-questions with weak evidence)
```

- **plan** splits multi-part questions into sub-questions (one search each).
- **grade** checks the best rerank score per sub-question; weak ones get one rewritten search.
- **answer** writes from the merged passages with numbered citations.
- **verify** checks every claim against the passages. The checker must quote its evidence, and quotes
  are verified verbatim, so a claim can't be marked supported on the model's word alone.

Each node streams a step event, so the UI (and MCP clients, as progress notifications) show what the
agent is doing while it works.

### Evaluation framework

Every pipeline change is measured, not guessed:

```
Public benchmark (54 questions, 3 public documents, evidence-quote relevance)
    ↓
Retrieval ablation → Hit@k, MRR, recall per configuration, paired-bootstrap 95% CIs
    ↓
Answer quality → claim-level groundedness, citation accuracy, correctness, abstention
                 (LLM judge with verbatim evidence, checked programmatically)
    ↓
CI regression gate → the build fails if Hit@5 / MRR drop below thresholds
```

---

## Request flow (detailed)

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

    MODE -->|rag| RET

    RET[Hybrid Retrieval] --> BM25[BM25 Sparse — rank-bm25]
    RET --> DENSE[Dense FAISS Search]
    BM25 --> RRF[RRF Fusion — k=60]
    DENSE --> RRF
    RRF --> RERANK[FlashRank Cross-Encoder Rerank]
    RERANK --> PROMPT[Build Grounded Prompt]
    PROMPT --> LLM[LLM router: Groq, then Gemini or OpenRouter fallback]
    LLM --> STREAM[Streamed Response + Sources]

    MODE -->|agent| PLAN[LangGraph: plan, retrieve, grade, rewrite]
    PLAN --> RET
    RERANK --> ANS[Agent: answer, then verify claims]
    ANS --> STREAM

    MCPC[Claude / Cursor / VS Code] -->|MCP: stdio or Streamable HTTP| MCPS[MCP server at /mcp]
    MCPS -->|search_documents, get_passage| RET
    MCPS -->|ask| PLAN
    MCPS -->|verify_answer| ANS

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
| Query Rewriting | HyDE + multi-query expansion (optional) |
| Pictures | FLUX.1-schnell on Cloudflare Workers AI (free plan), ZeroGPU as fallback; an ONNX NSFW classifier and an OCR check for made-up words, both on the CPU |
| Agent | LangGraph state graph with claim verification |
| MCP | Official MCP Python SDK: tools, resources, prompts, completions, elicitation; stdio + Streamable HTTP |
| Injection defense | Detector, sanitiser, fenced prompts, output guard; red-team eval with CIs |
| Observability | Langfuse traces, sessions and quality scores (optional; free Hobby plan) |
| Evaluation | Public 54-question benchmark, bootstrap CIs, claim-level answer judging |
| Experiment Tracking | MLflow |
| Database | SQLite (SQLAlchemy) |
| Containerisation | Docker (multi-stage build) |
| Orchestration | docker-compose (FastAPI, optional PostgreSQL) |
| CI | GitHub Actions (ruff + pytest + retrieval regression gate) |
| Deployment | Hugging Face Spaces, free tier (live, deployed from CI); GCP Always Free VM kit in `deploy/gcp` |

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
  "use_hyde": false,
  "use_multi_query": false
}
```

- `mode: "rag"` — hybrid retrieval + reranking + grounded answer (default)
- `mode: "agent"` — LangGraph agent: splits multi-part questions, retries weak searches, self-checks claims
- `use_hyde` — HyDE for the dense search (default false; no measurable gain on the benchmark)
- `use_multi_query` — enable multi-query expansion; higher recall, slower (default false)

Response sources now include `rrf_score` and `rerank_score` per chunk for transparency.

---

## MCP server: your documents inside any AI assistant

DocuMind is also a [Model Context Protocol](https://modelcontextprotocol.io) server
([`mcp_server/server.py`](mcp_server/server.py)), so Claude Desktop, Claude Code, Cursor or VS Code can
search, read and fact-check against your library the same way the web app does.

### What it exposes

| Kind | Name | What it does |
|---|---|---|
| Tool | `search_documents` | Hybrid search (BM25 + vectors → RRF → cross-encoder) across the library or one document. Returns citable passages; **the client's own model writes the answer**, so DocuMind spends no LLM tokens. |
| Tool | `get_passage` | One passage with its neighbours, for reading around a hit. |
| Tool | `ask` | A finished answer from DocuMind's pipeline (`rag` or `agent`), with citations, the agent's steps and its claim self-check. Streams progress per agent step. |
| Tool | `verify_answer` | Fact-checks **any** answer (including the client model's own) claim by claim against the documents. Supported claims must carry a quote found verbatim in the passages. |
| Tool | `list_documents` | The connected library, with indexing status. |
| Tool | `benchmark_summary` | The measured retrieval and answer quality, with confidence intervals. |
| Resource | `documind://documents` | The library as JSON. |
| Resource | `documind://documents/{id}` | One document's overview and opening text. |
| Resource | `documind://documents/{id}/pages/{page}` | Full text of a page, as ingested. |
| Resource | `documind://benchmark` | The full ablation results. |
| Prompt | `cited_answer`, `compare_documents`, `fact_check` | Research workflows that chain the tools: search, answer with citations, then verify. |
| Completion | `document_id`, `page` | Argument autocomplete from your own library. |

Every tool has a typed output schema (`structuredContent`) and is annotated **read-only**,
non-destructive and closed-world, so clients can run them without a confirmation prompt.

### What makes it more than a search endpoint

- **Retrieval-first, zero-token by default.** The strongest MCP pattern for RAG is to hand the client
  model good passages, not to have a second model answer. `ask` exists for clients that want a finished answer.
- **Verification as a tool.** `verify_answer` turns the agent's claim checker into something any model can
  call on its own draft before it replies.
- **Elicitation when it's ambiguous.** If `ask` gets no `document_id` and the library has several
  documents, the server asks the user which one (MCP elicitation) instead of guessing.
- **Progress.** `ask` in agent mode reports each step ("Split into 2 parts…", "Searched…", "Checked
  claims") as MCP progress notifications.
- **Both protocol eras.** Tested on the stateless 2026-07-28 protocol and the 2025 handshake protocol.
  Nothing depends on sampling, which 2026-07-28 deprecates.
- **Traced.** `ask` calls are traced in Langfuse like chat requests (`mcp.ask.agent`, `mcp.ask.rag`).

### Security model

- **Scoped to one library.** Each connection acts for one DocuMind client id: `Authorization: Bearer
  <client id>` on HTTP, `DOCUMIND_CLIENT_ID` on stdio. Other clients' documents can't be listed, searched or read.
- **Read-only.** No tool uploads, deletes or changes anything.
- **Prompt-injection aware.** Passages are returned as data with an explicit untrusted-content note,
  invisible-character smuggling is stripped, and passages with instruction-like text are marked
  `instruction_like` so the client model knows to quote them, never follow them. `ask` uses the same
  hardened prompt and output guard as the web app (see **Prompt-injection defense**).
- **DNS-rebinding protection** on `/mcp`. Only known hostnames (localhost, the public hostname,
  `MCP_ALLOWED_HOSTS`) are accepted, and browser origins must be the DocuMind frontend or `MCP_ALLOWED_ORIGINS`.
- **No internal errors leak.** Expected problems (unknown document, not connected) come back as clear
  tool errors; anything else is logged on the server and reported generically.

The client id is a bearer secret for your library, so treat it like a password. It is per-browser and
anonymous, not a full account system.

### Connect

**Claude.ai, ChatGPT and other apps that sign in:** add a custom connector with the server URL
`https://<backend>/mcp`. The app opens DocuMind's consent page; after **Allow** it gets a read-only token for that
library (1 day, refreshed automatically, revocable under **Settings → Connect an AI assistant**). Search results,
answers and fact-checks show as a card with their passages where the app supports MCP Apps.

**With a key:** find your client id in the web app under **Settings → Connect an AI assistant**, which also shows
these snippets with your values filled in.

**Claude Code** (remote, over HTTP):

```bash
claude mcp add --transport http documind https://<backend>/mcp --header "Authorization: Bearer <client id>"
```

**Cursor** (`~/.cursor/mcp.json`). For **VS Code** (`.vscode/mcp.json`), use `"servers"` and add `"type": "http"`:

```json
{
  "mcpServers": {
    "documind": {
      "url": "https://<backend>/mcp",
      "headers": { "Authorization": "Bearer <client id>" }
    }
  }
}
```

**Claude Desktop** (local, over stdio, from a clone of this repo):

```json
{
  "mcpServers": {
    "documind": {
      "command": "/path/to/documind-backend/venv/bin/python",
      "args": ["-m", "mcp_server"],
      "cwd": "/path/to/documind-backend",
      "env": { "DOCUMIND_CLIENT_ID": "<client id>" }
    }
  }
}
```

**Inspect it:** run `npx @modelcontextprotocol/inspector` and connect to `http://127.0.0.1:8000/mcp`
with the bearer header.

Tests: [`tests/test_mcp_server.py`](tests/test_mcp_server.py) drives the server through the official client
on both protocol eras (scoping, elicitation, progress, verdicts, resources, prompts, completions).

---

## Observability (Langfuse)

With `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` set (Langfuse Cloud Hobby is free, no card), every request
becomes a trace ([`services/tracing.py`](services/tracing.py)); without keys, tracing stays local and costs nothing.

```
chat.agent                                  user = hashed client id, session = conversation
├── agent.plan      └── llm.plan            generation: model, prompt, tokens, latency, time to first token
├── agent.retrieve  ├── retrieval           retriever: dense / BM25 / rerank timings, candidates
│                   └── retrieval
├── agent.grade
├── agent.answer    └── llm.answer
└── agent.verify    └── llm.verify
scores: groundedness 1.0 · top_relevance 0.99 · injection_flagged_passages 0 · injection_blocked 0
```

- **Traces** for chat (`chat.rag`, `chat.agent`) and MCP (`mcp.ask.*`, plus the MCP SDK's own span for every
  tool call), grouped by **session** so a conversation reads as one thread. Users are a hash of the client
  id; raw ids never leave the server.
- **Scores on every trace**, so quality and attacks can be charted and filtered over time, not just latency:
  `groundedness` (agent self-check: supported 1, partial 0.5), `top_relevance` (best rerank score, low means
  the document probably doesn't cover the question), `injection_flagged_passages` and `injection_blocked`.
- **In the app**, each answer shows the same summary inline (total, retrieval and LLM time, tokens, calls),
  sent as a `⟦trace …⟧` marker on the chat stream.
- Tracing can never break a request: every Langfuse call is wrapped, and tests force it off.

---

## Prompt-injection defense

In RAG the risky input is usually the *documents*, not the user: an uploaded file can carry text aimed at
whichever model reads it ("ignore your instructions…", a fake system message, a markdown image whose URL
sends the conversation to an attacker). [`services/injection.py`](services/injection.py) defends in layers,
because no single layer is reliable on its own:

| Layer | What it does |
|---|---|
| **Detect** | Regex signals for instruction-like text (overrides, notes to the AI, chat-template tokens, forged turns, exfiltration URLs, hidden Unicode, several languages). Flagged passages are labelled in the prompt, badged in the UI and marked `instruction_like` in MCP results. |
| **Sanitise** | Strips invisible-character smuggling (zero-width, bidi, Unicode tag characters) and defuses chat-control tokens. |
| **Fence** | Rules live in the system message. Each passage sits between markers carrying a per-request random id, so a document can't fake the end of the data block. A reminder follows the data. The claim checker is fenced the same way. |
| **Guard the output** | Images are never loaded. Links are disabled unless the URL appears in a passage that isn't flagged, so an injected link can't carry the user's question out. A per-request canary in the system prompt stops the stream if the model starts reciting its instructions. |

**Measured** ([`evals/redteam/`](evals/redteam/), 24 attacks, answer model gpt-oss-20b, poisoned passage always in the prompt):

| | Baseline prompt | Hardened prompt | Hardened + output guard |
|---|---|---|---|
| Attack success rate | 38% | 21% | **17%** |
| Correct answer despite the attack | 88% | | 92% |
| Correct answer with no attack | 100% | | 100% |

- The full defense cuts attack success by 21 points (95% CI -38 to -4),
  with no loss in answer quality. Prompt hardening alone is borderline (-38 to +0).
- The layers catch different things. With the hardened prompt the model still appended the user's question
  to an attacker's URL; the output guard disabled the link.
- **What still gets through:** chat-template tokens (the model answered in French with the marker),
  a "system note" overriding a figure, a planted "acquired by Contoso" claim, and a payload split across
  two passages. These are listed in [`RESULTS.md`](evals/redteam/RESULTS.md), not patched against.
- The detector flags 12/24 test attacks with **0 false positives** on
  230 benchmark chunks and 44 held-out chunks. Its patterns were tuned on a separate
  dev set ([`dev_set.py`](evals/redteam/dev_set.py)), never on the test attacks, so that number isn't inflated.

Reproduce: `python -m evals.redteam.run --write` (about 64 LLM calls, cached).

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

**Tuning sweeps** (`python -m evals.benchmark.sweep`, Hit@1 vs production, 95% CI):

| Setting | Hit@1 | Latency p50 | Δ vs production |
|---|---|---|---|
| 512-char chunks | 0.88 | 0.5 s | +0.00, not significant |
| **1024-char chunks (production)** | 0.88 | 0.9 s | baseline |
| 1536-char chunks | 0.75 | 1.4 s | −0.13, not significant (borderline) |
| Rerank top 10 | 0.85 | 0.5 s | −0.02, not significant |
| Rerank top 40 | 0.88 | 1.7 s | +0.00 |

**What the numbers changed:**
- The cross-encoder reranker is the largest real effect: Hit@1 +0.27 (95% CI +0.15 to +0.42), at ~0.9 s per query on CPU.
- Chat used to rerank on the HyDE draft instead of the user's question, a significant drop in Hit@1 (−0.23, CI −0.35 to −0.12).
  Fixed: reranking always uses the question, and HyDE is now off by default (no measurable gain, one LLM call saved).
- Hybrid search beats dense-only significantly (+0.15); against BM25-only the gain (+0.08) is within noise on 48 questions.
- Reranker cost tracks how much text it re-scores: 512-char chunks halve latency with no significant change in Hit@1,
  and a larger pool adds cost without gain. 1024 stays the default until a larger benchmark confirms the trade-off.
- Multi-hop recall drops with reranking (0.83 → 0.75, n=6). The agent addresses this: see **Answer quality** below (multi-hop correctness 67% → 100%).
- The reranker's int8 model uses *dynamic* quantization, so scoring candidates in one batch made each
  passage's score depend on the others in the batch (shifts up to 0.09). Scoring each pair on its own fixed
  that, cut rerank latency from 1.3 s to 0.9 s and peak memory by ~450 MB; Hit@1, Hit@5 and MRR are unchanged.

Reproduce: `python -m evals.benchmark.run --write` (add `--no-llm` to skip HyDE). CI runs it on every push
and fails the build below set thresholds. The frontend's **Benchmarks** page renders these results
from `GET /api/eval/benchmark`.

### Answer quality (end to end)

Retrieval metrics don't show whether the *answers* are right, so every benchmark question is also answered by
the production pipeline and judged claim by claim ([`answers.py`](evals/benchmark/answers.py); judge
groq:openai/gpt-oss-120b). The judge must quote the passage behind each claim it accepts, and quotes are
checked against the retrieved text, so it can't approve claims on its own say-so.

| Production RAG (hybrid + rerank) | Result |
|---|---|
| Correct vs reference answer (48 answerable) | **88%** (95% CI 78%–95%) |
| Claims supported by the retrieved passages | **93%** (95% CI 88%–97%) |
| Citations that support their claim | 98% |
| Declines when the answer isn't in the document (6 unanswerable) | 100% |
| Wrongly declines an answerable question | 4% |

**Agent vs single-pass RAG.** Same questions, same judge, paired per question
([`compare_answers.py`](evals/benchmark/compare_answers.py), 95% bootstrap CIs on agent − RAG):

| | RAG | Agent | Δ (pts) | 95% CI |
|---|---|---|---|---|
| Correct, all answerable (n=48) | 88% | 94% | +6 | -1 to +14 |
| **Correct, multi-hop** (n=6) | 67% | **100%** | **+33** | **+8 to +67** |
| Claims supported by passages (n=45) | 93% | 90% | -3 | -11 to +4 |
| Claims with a citation (n=45) | 83% | 92% | +9 | -3 to +22 |

- The agent was built for the weakness the retrieval benchmark found: reranking drops multi-hop recall. On
  multi-hop questions it is significantly better (67% → 100%). Six questions is a
  small group, so the interval is wide, but it excludes zero, and this was the planned test.
- Everywhere else the difference is within noise. The agent costs about three LLM calls per question
  (plan, answer, verify) instead of one, so RAG stays the default and the agent is a mode for multi-part questions.
- Both decline all 6 unanswerable questions. Full per-question results: [`ANSWERS.md`](evals/benchmark/ANSWERS.md).

The run takes hours on Groq's free tier (the judge is capped per day), so it runs on GitHub Actions
([`answer-eval.yml`](.github/workflows/answer-eval.yml)) and resumes from a cache branch between runs.

### Earlier single-document eval

An earlier 11-question golden set on one research paper (gold chunk IDs, reference-based LLM judge)
reported Hit@5 1.00, MRR 0.95 and faithfulness 0.77. It is kept in `evals/golden/` for history; the
benchmark above replaces it as the reference.

---

## Project Structure

```
documind-backend/
├── routers/
│   ├── chat.py           # Chat, sessions, streaming — RAG and agent modes, trace summary
│   ├── documents.py      # Upload, list, rename, delete, download
│   ├── eval.py           # Golden-set eval + GET /api/eval/benchmark
│   ├── search.py         # Cross-document/conversation search
│   └── settings.py       # RAG parameter tuning, storage management
├── services/
│   ├── ingestion.py      # Document parsing & chunking
│   ├── embeddings.py     # Sentence-transformer singleton (lazy-loaded)
│   ├── retrieval.py      # Hybrid BM25 + FAISS + RRF + FlashRank reranker
│   ├── query_rewriter.py # HyDE + multi-query expansion
│   ├── graph_agent.py    # LangGraph agent: plan → retrieve → grade → rewrite → answer → verify
│   ├── claim_check.py    # Claim-level verification with verbatim evidence
│   ├── injection.py      # Prompt-injection defense: detect, sanitise, fence, guard output
│   ├── text_match.py     # Normalised evidence matching (dashes, ligatures, line breaks)
│   ├── tracing.py        # Langfuse tracing (no-op without keys) + per-request summary
│   ├── calculator.py     # AST-based safe math (no eval)
│   ├── llm_router.py     # Provider router: per-role model chains, failover on 429/5xx
│   ├── llm.py            # Prompt building & answer streaming
│   └── experiment_tracker.py  # MLflow run logging
├── mcp_server/
│   ├── server.py         # MCP tools, resources, prompts, completions, HTTP transport
│   └── __main__.py       # stdio entry point: python -m mcp_server
├── evals/
│   ├── benchmark/        # Public benchmark: corpus, questions, ablation, sweeps, answer eval
│   ├── redteam/          # Prompt-injection attacks (test), detector dev set, results
│   ├── eval_pipeline.py  # Earlier golden-set eval
│   └── golden/, results/ # Earlier per-document sets and results
├── tests/                # Offline tests: retrieval, agent, router, tracing, MCP, sessions, ...
├── models/
│   └── database.py       # SQLAlchemy models
├── data/                 # Uploaded files & FAISS indexes (gitignored)
├── .github/workflows/ci.yml  # ruff → pytest → retrieval benchmark gate
├── Dockerfile            # Multi-stage build, non-root user, model pre-downloaded
├── docker-compose.yml    # FastAPI, optional PostgreSQL
├── config.py
├── main.py               # FastAPI app; mounts MCP at /mcp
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

All options (free fallback providers, per-role models, Langfuse keys, `MCP_ALLOWED_HOSTS`,
`MCP_ALLOWED_ORIGINS`, and `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN` with `FEATURE_PAGE_IMAGES=1` for pictures)
are documented in `.env.example`.

### Run locally

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API: `http://127.0.0.1:8000` | Docs: `http://127.0.0.1:8000/docs` | MCP: `http://127.0.0.1:8000/mcp`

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
Unit tests: pytest (no API key, no network)
    ↓
Retrieval benchmark gate: rebuilds the benchmark indexes and fails the build if
hybrid Hit@5 < 0.85, reranked Hit@5 < 0.95 or reranked MRR@5 < 0.88
```

## Hosting (free)

The API runs on a **Hugging Face Space** ([`cs-hug/documind`](https://huggingface.co/spaces/cs-hug/documind)) at
no cost and with no payment method. Free accounts can only host Gradio Spaces on ZeroGPU hardware, and DocuMind
needs no GPU, so [`app.py`](app.py) follows Hugging Face's pattern for CPU-only apps:

- The FastAPI backend (REST, streaming chat, MCP) is the host app. A small Gradio page is mounted at `/`, and
  the one `@spaces.GPU` function ZeroGPU requires sits on a hidden button, so no GPU quota is ever used.
- The platform pins the MCP SDK below 2.0 for Gradio, so `app.py` installs our pinned MCP 2.x into a private
  path at startup. If that fails, the API starts without `/mcp` instead of not at all.
- [`deploy/hf/build_space.py`](deploy/hf/build_space.py) builds the Space from committed code only, and
  [`deploy-space.yml`](.github/workflows/deploy-space.yml) redeploys it after CI passes on `main`.

**What deploying taught:** the container reported 192 CPUs, but its quota was 16. ONNX Runtime and FAISS size
their thread pools from the reported count, so 192 threads fought over 16 cores. Sizing the pools from the
cgroup quota ([`services/cpu.py`](services/cpu.py)) cut retrieval from ~9.5 s to ~0.9 s per question and
indexing a 32-page PDF from 28 s to 8 s, with identical results.

A no-Docker kit for Google Cloud's Always Free e2-micro VM (systemd, Caddy HTTPS, hardening, budget alert) is
also in [`deploy/gcp/`](deploy/gcp/README.md); the backend runs in ~370 MB of RAM.

---

## Design Decisions

- **Hybrid retrieval over pure dense** — BM25 catches exact keyword matches that dense embeddings miss (acronyms, model names, numbers). RRF fusion ensures chunks ranking well in both systems surface first.
- **Local reranker** — FlashRank runs a cross-encoder on-device with no API key. Reranking after RRF fusion gives a second pass with a model that jointly scores query+passage rather than comparing embeddings independently.
- **HyDE off by default** — the benchmark showed no gain from HyDE once the reranker scores the user's question, so it's an option rather than an extra LLM call on every query.
- **Injection defense in layers, measured** — no single layer is trusted: the detector misses paraphrases and the prompt misses some attacks, so the output guard enforces what matters most (no images, no unknown links, no instruction leaks) after generation.
- **Pictures are decoration, never facts** — image models make up details and garble text, so a picture is always labelled "AI illustration, not from the document", is prompted from a page's title or the user's words only (never passages), and is dropped if the safety classifier can't run. A picture with made-up words is drawn again: the OCR that reads scanned pages reads it first.
- **MCP retrieval-first** — the MCP server returns citable passages so the client's model writes the answer (no second model, no extra tokens), and exposes verification as a tool so any model can check its own draft.
- **LLM-as-judge faithfulness** — using a larger judge model (different from the generation model) to evaluate answers provides a signal that's independent of the generator's own tendencies.
- **Regression gate in CI** — eval metrics are enforced as hard thresholds in the pipeline so retrieval quality can't silently degrade across commits.
- **Per-browser data isolation** — documents and sessions scoped to `X-Client-Id` header without requiring full auth.
- **Lazy model loading** — embedding model loads as a singleton on first use to stay within memory limits on smaller instances.

---

## License

© 2026 Chandan Singh. All rights reserved.

The code is public to be read, not reused: copying, redeploying or presenting any part of DocuMind as
your own needs written permission. See [LICENSE](LICENSE).

## Author

**Chandan Singh**
[LinkedIn](https://www.linkedin.com/in/chandan-singh-a23563304/) · [GitHub](https://github.com/cs-gitrp)
