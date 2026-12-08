# DocuMind 2.0: Product Requirements

**Status:** approved scope, 3 Dec 2026 · **Owner:** Chandan · **Companion docs:** [TRD](TRD.md) (how) · [Plan](PLAN.md) (when)

## 1. Vision

DocuMind 1.0 proved the engine: hybrid retrieval, a self-checking agent, prompt-injection defense, an MCP server
and a public benchmark. It answers questions well, but it still feels like a demo: you type, it answers.

DocuMind 2.0 turns that engine into **a complete AI assistant for documents**. You can talk to a document,
see it, have it do work for you, and check everything it says. You never need to know what RAG is.

> **Talk to it. See it. Get work done. Trust every word.**

Three things set it apart, and every feature has to protect them:

1. **Grounded by construction.** Every answer, diagram node, chart bar, quiz answer, action item and spoken
   sentence points to the passage it came from. Anything without a source is dropped or labelled as
   reasoning.
2. **Measured, not claimed.** Each new capability ships with its own evaluation: voice parity, Hindi parity,
   map grounding, verifier agreement and so on. The published benchmark numbers never drift silently.
3. **Free to run forever.** No paid API, no card on file: free-tier LLMs, a free ZeroGPU Space, models in the
   browser, and our own small models trained on free GPUs.

## 2. The problem

People don't want to "query a vector store". They want to:

- understand a long document fast, without reading all of it;
- ask the way they speak (out loud, in Hindi, with "why?" and "the second one");
- see the structure (who relates to what, what happens in which order, what the numbers say);
- turn a document into something done (deadlines in a calendar, a review checklist, a shareable report);
- know when the answer is solid and when it isn't.

Most "chat with your PDF" tools stop at a text box and an unchecked answer. That is the gap.

## 3. Users

| Persona | Who | What they need most |
|---|---|---|
| **Asha, the non-technical reader** | Reads contracts, policies, medical or government papers; more comfortable in Hindi or Hinglish; often on a phone | Voice, Hindi, simple explanations, "what do I have to do and by when" |
| **Rahul, the student** | Long papers and textbooks before exams | Brief, map of concepts, glossary, quizzes with sources |
| **Meera, the professional or analyst** | Reports, contracts, decks; needs output she can forward | Charts from the numbers, templates (contract review, digest), export and share, contradiction checks |
| **Dev, the developer or power user** | Uses DocuMind from an IDE (MCP) or the browser | Browser extension, MCP tools, API, transparency (scores, traces, models) |

## 4. Product principles

1. **Every output cites, or it says it's reasoning.** The rule we already apply to answers extends to maps,
   charts, audio, quizzes and actions.
2. **The benchmark is frozen ground.** Existing first-turn prompts stay byte-identical (a test enforces it).
   New behaviour gets a new pipeline version and its own evaluation. We never tune on the benchmark set.
3. **Degrade, never break.** Each feature has a fallback when a free quota runs out: GPU → CPU, Groq →
   Gemini → OpenRouter, browser TTS → server TTS → text only. The user sees a quiet note, not an error.
4. **Show the machinery to those who want it.** Simple labels by default; scores, traces, models and costs
   one click away.
5. **Accessible by default.** Voice in and out, keyboard first, screen-reader labels, both themes.

## 5. Scope of this release (2.0)

Each feature has an ID used in the TRD and the plan. Priority: **P0** must ship · **P1** should ship · **P2**
ship if time allows in its phase.

### 5.1 Talk: speak to your document

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| T1 | **Voice mode (push-to-talk)** | P0 | Hold the mic, speak, see the transcript, hear the answer while it streams. Citations stay on screen; speech says "on page 4" instead of "[2]". | Time to first audio under 2.5 s (median, warm); works in Chrome, Edge and Firefox on desktop and Android Chrome. |
| T2 | **Hands-free conversation** | P0 | Turn on "conversation": it listens, detects when you stop, answers, then listens again. Talk over it to interrupt. | Interrupting stops the audio within 300 ms; no self-triggering from its own voice (echo cancellation on). |
| T3 | **Voice parity benchmark** | P0 | A public number: spoken questions score the same as typed ones. | Published on the Benchmarks page: transcription error rate and the correctness/groundedness difference between voice and text, with confidence intervals. |
| T4 | **Hindi and Hinglish** | P0 | Ask in Hindi or Hinglish (voice or text), get the answer in the same language, with the original passages cited. | Hindi parity benchmark published (translated question set); answer language matches question language ≥ 95%. |

### 5.2 See: understand a document at a glance

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| S1 | **Document brief** | P0 | Opening a document shows a summary, key numbers, a clickable outline and 4 suggested questions. No empty chat box. | Generated once per document and cached; every key number cites a passage. |
| S2 | **Original document with highlights** | P0 | Clicking a citation opens the real PDF page with the passage highlighted. | Highlight lands on the right text for ≥ 95% of citations on the benchmark corpus. |
| S3 | **Map this document** | P0 | One click: an interactive concept map / knowledge graph. Every node and link cites its passage; clicking a node opens it. | 100% of shown nodes have a citation; ≥ 90% of node claims supported by the verifier (M2). |
| S4 | **Visual answers** | P0 | "Sketch the process" → flowchart; "timeline" → timeline; "compare A and B" → table. | Rendered from a validated schema; uncited elements are dropped; export as PNG/SVG and Mermaid. |
| S4+ | **Visuals 2: diagrams, pages, images** | P0 | "Draw the architecture" → a layered diagram (also tree, mind map, side by side); "add the deployment layer" / "make it a tree" edits it; "make me an explainer / infographic / report" → a full generated page beside the chat; "draw an image of …" → an AI illustration. | Every box, arrow and page fact cites a passage and is checked (unsupported removed); generated pages run sandboxed with no network; images are always labelled "AI illustration, not from the document" and never carry facts. |
| S5 | **Charts from the document's numbers** | P1 | "Chart the revenue by segment" → a chart where every bar cites its source. | Numbers match the passage text exactly (string-level check). |
| S6 | **Audio overview** | P1 | A short two-voice audio discussion of the document, with a transcript where each line cites its passage. | Script grounded and verified before audio is generated; English first, Hindi if T4 voices allow. |

### 5.3 Read: any document, any reader

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| U1 | **Scanned PDFs, tables and charts** | P0 | Scans, slides and charts become searchable: "what does the chart on page 5 show?" works. | On a scanned test set, answers reach ≥ 90% of the score of the same documents as born-digital text. |
| U2 | **Reading level and glossary** | P1 | A "simple / standard / expert" switch; jargon defined from the document, with hover definitions in the evidence panel. | Glossary entries cite their definition passage; "simple" answers score lower on a readability metric with no groundedness loss. |
| U3 | **Study mode** | P1 | Quizzes and flashcards from the document; each answer links to its passage; wrong answers explain why. | ≥ 95% of quiz answers supported by the verifier. |

### 5.4 Do: let the document do work

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| D1 | **Actions and deadlines** | P0 | A checklist of obligations, to-dos and deadlines found in the document; add deadlines to a calendar (.ics for Google, Outlook, Apple). | Each item cites its passage; dates normalised; precision ≥ 90% on a labelled set. |
| D2 | **Templates** | P1 | One-click jobs: Contract review, Paper digest, Meeting notes → action items, Policy summary. Structured output. | Each template has a schema and a small eval set; runs through the agent with self-check. |
| D3 | **Export and share** | P0 | Export an answer or a conversation as Markdown or PDF with citations; create a read-only share link (revocable). | Share link shows answers, evidence and citations; revoking makes it 404 immediately. |
| D4 | **Browser extension** | P1 | "Ask this page": send the page, PDF or YouTube video (its transcript) you're on to DocuMind and ask in a side panel, by voice too. Citations scroll to the text on the page. | Works in Edge, Chrome and Firefox; minimal permissions; free distribution (see TRD). |
| D5 | **Import from a link** | P0 | Paste a URL (article, web page or PDF link) and talk to it like an uploaded file. | Clean text for ≥ 90% of a test set of popular sites; private and local addresses refused (SSRF-safe). |
| D6 | **Import from Google Drive** | P1 | Pick a PDF, DOCX or Google Doc from your Drive and import it. | Uses the Google Picker with the per-file `drive.file` permission only; Google Docs exported to PDF; no access beyond the picked files. |

### 5.5 Trust: know when to believe it

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| R1 | **Feedback** | P0 | Thumbs up/down with a reason (wrong, not cited, incomplete, other). A Quality page shows trends. | Feedback stored and sent to Langfuse as scores; thumbs-down cases flow into a review set (never into the benchmark). |
| R2 | **Partial answers and confidence** | P0 | "The document covers X but not Y" instead of a flat answer or a flat refusal; a confidence indicator with its reasons. | No change to frozen prompts; coverage computed by the verifier; calibration measured on a labelled set. |
| R3 | **Contradiction and gap finder** | P1 | A scan of the document against itself: totals that don't add up, statements that conflict, promised sections that never appear. | Each finding cites both passages; precision ≥ 80% on a seeded test set. |
| R4 | **Live evaluation** | P1 | A nightly job scores a sample of real answers for groundedness; the trend sits next to feedback on the Quality page. | Runs on GitHub Actions within free quotas; results public (no user content published, scores only). |
| R5 | **Scale and resilience** (added 5 Dec 2026) | P1 | The app stays responsive when many people upload and ask at once: heavy work queues fairly with a visible position, limits answer politely with a retry time, failures of free providers don't break answers. | Bounded job queue (priorities, per-user fairness, cancel, idempotency) surviving restarts; per-minute token buckets with `Retry-After`; timeouts, retries with jitter and circuit breakers on every external call; Redis-backed queue/limits/caches when `REDIS_URL` is set (in-memory otherwise); a docker-compose scaled profile (load balancer, 2 API replicas, worker, Redis, Postgres) and a Locust load test with published p50/p95 and throughput for both setups; a decision record on why not Kafka. |

### 5.6 Flow: conversation that feels natural

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| C1 | **Suggested follow-ups** | P0 | 2–3 next questions under each answer. | Suggestions answerable from the document ≥ 90% (no dead ends). |
| C2 | **Auto mode** | P0 | DocuMind picks fast answer, agent, visual answer or brief by itself, and says why ("Agent: your question has two parts"). | Router accuracy measured on a labelled set; user can always override. |
| C3 | **Answer cache** | P1 | Repeated or near-identical questions answer instantly, marked "cached". | False-hit rate < 1% on a paraphrase/near-miss set. |
| C4 | **Learn beyond the document** (added 5 Dec 2026) | P1 | When the document doesn't cover a question, or barely mentions a term, DocuMind looks it up on the web instead of ending the conversation: the document's part first, then a clearly labelled "From the web" part tied back to where the term appears. On by default, off in Settings. | Web claims are cited as web sources ([W1]), never as the document, and verified against the fetched page; "nothing reliable found" said honestly. Benchmark questions trigger no search (false-trigger rate published, scores unchanged); attribution correct on a beyond-the-notes set; red-team poisoned page fails. Search provider chosen by measured answer quality among no-card free tiers. |

### 5.7 Accounts: optional, never required

| ID | Feature | Pri | What the user gets | Acceptance |
|---|---|---|---|---|
| A1 | **Optional sign-in and sync** | P1 | Sign in with Google or GitHub to see your documents, chats, artifacts and share links on any device. Without signing in, everything works as today. On first sign-in, this device's documents move into the account. | Anonymous use unchanged; claim flow moves all device data; "delete my account" removes every row and file. |

### 5.8 Learn: our own trained models

| ID | Feature | Pri | What it does | Acceptance |
|---|---|---|---|---|
| M1 | **Intent classifier** | P0 | Replaces the regex rules: small talk, fact question, opinion, visual request, multi-part, summary. Multilingual (English, Hindi, Hinglish). | Beats the regex baseline on macro-F1; < 20 ms on CPU; none of the 54 benchmark questions misrouted. |
| M2 | **Claim verifier** | P0 | A small model that judges whether a passage supports a claim. Used by the agent self-check, maps, quizzes, contradiction finder. | ≥ 90% agreement with the LLM verifier on held-out data; ≥ 10× faster; frees LLM quota. |
| M3 | **Fine-tuned retrieval** | P1 | Embedder (and possibly reranker) fine-tuned on question–passage pairs from documents outside the benchmark. | Better recall@5/MRR on a validation set; benchmark touched once at the end, both numbers published. |
| M4 | **Entity and relation extraction** | P0 | Finds people, organisations, products, dates, amounts and their relations for the map (S3) and actions (D1). | Precision measured on a labelled sample. |
| M5 | **Models page and model cards** | P0 | One page listing every model we trained or use: data, metrics vs baseline, licence, link to the Hub. | Every M-model has a public model card with its numbers. |

## 6. Success metrics

| Area | Metric | Target |
|---|---|---|
| Quality (frozen) | Published benchmark: 88% correct, 93% grounded, 6/6 declines, red-team 17% | Unchanged for existing modes (guard test) |
| Voice | Time to first audio (median, warm) | < 2.5 s |
| Voice | Correctness difference, voice vs text | within 3 points |
| Hindi | Correctness difference, Hindi vs English questions | within 5 points |
| Visual | Grounded nodes in maps | 100% cited, ≥ 90% verified |
| ML | M2 agreement / speed-up | ≥ 90% / ≥ 10× |
| ML | M1 macro-F1 vs regex | higher, with zero benchmark misroutes |
| Engagement | Feedback given on answers | ≥ 5% of answers |
| Trust | Thumbs-down rate trend | falling release over release |
| Cost | Monthly spend | ₹0 |

## 7. Non-goals for 2.0

- Mandatory accounts: sign-in (A1) stays optional; the anonymous client-ID model keeps working.
- A Notion connector and server-side YouTube import (YouTube often blocks cloud servers; the extension reads
  transcripts from the page instead). Notion moves to 2.1.
- Multi-document chat and the workspace view (2.1; see the roadmap).
- Paid tiers, payments, or any paid API.
- Fine-tuning a large generative model (we fine-tune small, measurable models; generation stays on free LLMs).

## 8. Constraints

- **Cost:** ₹0. No-card free tiers only. ZeroGPU on the existing free Space (measured: about 5 GPU-minutes a
  day per account; see TRD §3).
- **Benchmark integrity:** existing prompts frozen; no tuning on benchmark or test sets.
- **Privacy:** documents stay in our storage; voice can run fully in the browser where possible; share links
  are opt-in and revocable.
- **Security:** every new model output (map labels, TTS text, quiz text, actions) passes the same
  injection/output guard as answers.

## 9. Release phases (summary)

| Phase | Theme | Features |
|---|---|---|
| 0 | Foundations | Push the pending work in batches; artifact store, jobs, quota governor, structured-output helper, GPU gateway |
| 1 | Feels like a product | R1, C1, S1, S2, D3 |
| 2 | Talk | T1, T2, T3, T4 |
| 3 | Learn I | M1 → C2, M2, M4 |
| 4 | See | S3, S4, S5, U2, U3 |
| 5 | Do and trust | D1, D2, R2, R3, C3 |
| 6 | GPU features | U1, C4 (after the ZeroGPU measurement), S6 |
| 7 | Learn II and ops | M3, M5, R4, R5 |
| 8 | Accounts and connectors | A1, D5, D6 |
| 9 | Reach and launch | D4, showcase refresh, case study 2.0, v2.0.0 |

Details, order and daily steps are in the [Plan](PLAN.md).

## 10. Roadmap after 2.0

What we deliberately leave for later, so there is a clear place to start next.

### 2.1: Many documents
- **Multi-document chat:** ask across several documents; citations name the document and page.
- **Cross-document compare:** "how do these two policies differ?", side by side, each claim cited.
- **Workspace view:** collections of documents, a cross-document knowledge graph, global search, recent
  activity.
- **Version compare:** upload v2 of a contract or report and see what changed and whether it matters.
- **Notebook:** pin answers and passages, then turn the pins into a cited report.
- **Notion connector**, and more sources (Dropbox, OneDrive, server-side YouTube import if a reliable free path appears).

### 2.2: Reach and privacy
- **Telegram bot:** talk to your documents from Telegram, voice notes included.
- **Personal-data scan:** detect names, phone numbers and IDs at upload and offer redaction; "delete my
  data".

### 2.3: Platform
- **Public API keys and an SDK**; more MCP tools (maps, actions, briefs).
- **Team spaces:** shared collections, comments on passages.
- **More languages** for documents themselves (not just questions), with a multilingual embedder.
- **Installable mobile app (PWA)** with offline reading of past briefs and maps.
