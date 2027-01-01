# Case study: building a RAG system you can trust, and proving it

**DocuMind** answers questions about your documents with citations: hybrid retrieval, a LangGraph agent
that checks its own claims, an MCP server, and prompt-injection defense. It runs in production on free
tiers. This page is about *how it was built*: what I measured, what the measurements showed, and what changed
because of them.

[Live app](https://documind-ai-ashy-ten.vercel.app) · [API](https://cs-hug-documind.hf.space/docs) ·
[Backend](https://github.com/cs-gitrp/documind-backend) · [Frontend](https://github.com/cs-gitrp/documind-ai)

---

## The problem

Most RAG demos stop at "it answers". The hard questions are different: is each retrieval stage actually
helping? Are the answers supported by the document, or only plausible? Can a document manipulate the model?
Does an "agent" earn its extra cost? I treated each as a measurement problem, not a design opinion.

## How it was measured

- **A public benchmark:** 54 questions (definition, factual, purpose, numeric, multi-hop, unanswerable) over
  two NIST publications and a fictional company report. Relevance is judged by **evidence quotes**, not chunk
  ids, so results survive re-chunking.
- **Paired bootstrap 95% confidence intervals** on every comparison. With 48 answerable questions, one
  question moves Hit@1 by 2 points, so a gap only counts when its interval excludes zero.
- **Claim-level answer judging:** an LLM judge splits each answer into claims, and every claim it accepts must
  quote the passage behind it. The quote is then checked programmatically against the retrieved text, so the
  judge can't approve a claim on its own say-so.
- **A red team with a dev/test split:** the injection detector was tuned only on a separate dev set; the 24
  test attacks were never used for tuning, and failures are reported rather than patched against.
- **CI gates:** retrieval quality is checked on every push; the build fails if Hit@5 or MRR drop.

## What the measurements changed

### 1. The reranker is the biggest real effect, and a bug was hiding behind it
Adding a cross-encoder reranker to hybrid search raised Hit@1 by **+0.27** (95% CI +0.15 to +0.42). The same
ablation exposed a bug: chat was reranking against the HyDE *draft answer* instead of the user's question,
costing **−0.23** Hit@1 (CI −0.35 to −0.12). Fixed: reranking always scores the question, and HyDE is off by
default because it added nothing measurable once that was fixed.

### 2. "Hybrid beats BM25" was not true on this data
Hybrid search beat dense-only significantly (+0.15), but against BM25 alone the gain (+0.08) is within noise.
The README originally claimed hybrid "beats both"; the confidence intervals corrected it.

### 3. The agent's gain is real, but only where it was designed to help
Agent vs single-pass RAG on the same 54 questions and the same judge: overall correctness 88% → 94%, **within
noise** (CI −1 to +14). On multi-hop questions, the weakness the retrieval benchmark had identified, it went
**67% → 100%** (+33 points, CI +8 to +67). That was the planned test, written down before the run. Because the
agent costs about three LLM calls per question, single-pass RAG stays the default.

A related finding explains *why* splitting helps: the cross-encoder scores compound questions near zero. "Where
can I find the full report, and what was the gross margin?" scored **0.0005** against the best passage, while
its halves scored 0.10 and 0.66. The agent's sub-questions score 94–100%.

### 4. Injection defense in layers, because no single layer is enough
Documents can carry text aimed at the model ("ignore your instructions…", fake system messages, image links that
leak the conversation). Attack success rate on 24 indirect-injection attacks:

| Baseline prompt | Hardened prompt | + output guard |
|---|---|---|
| 38% | 21% | **17%** (−21 points, CI −38 to −4) |

Correct answers didn't drop (100% with no attack, either way). The layers catch different things: with the
hardened prompt, the model still appended the user's question to an attacker's URL; the output guard disabled
the link. Four attacks still get through, and they're listed in the results rather than hidden. The detector
flags 12 of 24 test attacks with **zero false positives** on 274 clean chunks.

### 5. Free hosting forced real performance work
- **PyTorch removed.** The embedding model ran on PyTorch, which alone took ~435 MB. Running it on ONNX
  Runtime gave identical embeddings (cosine 1.0 across 234 texts) and an identical benchmark, and memory went
  from ~710 MB to ~370 MB under load.
- **A batch-dependent reranker.** The reranker's int8 model uses *dynamic* quantization, so a passage's score
  shifted by up to 0.09 depending on which other passages shared its batch. Scoring pairs one at a time made
  scores deterministic, cut rerank time from 1.3 s to 0.9 s, and cut a 490 MB memory spike to 33 MB.
- **Thread oversubscription.** On the hosting container, retrieval took ~9.5 s per question. The container
  reported **192 CPUs** while its cgroup quota was **16**, and ONNX Runtime and FAISS sized their thread pools
  from the larger number. Sizing them from the quota cut retrieval to **~0.9 s** and indexing a 32-page PDF
  from 28 s to 8 s, with identical results.

### 6. Production details that only show up in production
- The free hosting tier allows only GPU-flavoured Gradio apps, so the FastAPI backend runs as the host app with
  Gradio mounted inside it and a never-called GPU stub. I read the platform package's source to confirm its
  startup hooks before deploying.
- The platform pins an older MCP SDK for its own use; the app loads its own MCP 2.x into a private path at
  startup, and starts without `/mcp` instead of crashing if that ever fails.
- The platform's build checked out Git LFS *pointer files* instead of the sample PDFs; the app detects pointers
  and fetches the real files.
- The free disk is wiped on restart, so data is mirrored to a private dataset: restored at startup, committed
  every minute only when something changed, and pruned after 7 days. Its history is cleared within about 15 minutes
  of a change, so deleted files and chats are really gone. Verified end to end: upload → restart → the document answered correctly.

## What isn't proven yet

- The benchmark is small. Multi-hop results rest on 6 questions; a larger, held-out set would make the agent's
  headline result harder to dismiss.
- Answer quality depends on one LLM judge. On 72 hand-labelled claims the LLM verifier agrees with people 88.9% of the time (90.3% with the trained M2 first): good, not perfect.
- Accounts are optional (Google or GitHub, added in 2.0): without one, isolation is per browser by design, to keep the
  demo one click. Abuse is limited by per-visitor and per-network daily caps.

## Stack

FastAPI · LangGraph · FAISS + BM25 + FlashRank (ONNX Runtime) · Groq / Gemini / OpenRouter behind one
OpenAI-compatible router · MCP Python SDK · Langfuse · SQLite · Next.js · GitHub Actions · Hugging Face Spaces ·
Vercel. Everything runs on free tiers with no payment method.
