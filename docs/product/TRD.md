# DocuMind 2.0: Technical Requirements and Design

**Status:** draft for build, 3 Dec 2026 · **Companion docs:** [PRD](PRD.md) (what and why) · [Plan](PLAN.md) (order)

Feature IDs (T1, S3, M2 …) refer to the PRD.

## 1. Starting point (1.0, as built)

| Layer | Today |
|---|---|
| Web app | Next.js 16 / React 19 on Vercel (hobby). Pages: home, documents, chat, history, benchmarks, settings. |
| API | FastAPI, served by uvicorn inside a Gradio 6 app on a **free ZeroGPU Space** (`app.py`; GPU unused so far). |
| Ingestion | PyMuPDF / python-docx / txt → `RecursiveCharacterTextSplitter` → MiniLM embeddings (ONNX) → FAISS per document. Background task; status on `Document`. |
| Retrieval | BM25 + vectors, fused with RRF, reranked by a FlashRank cross-encoder (ONNX). |
| Generation | `llm_router`: roles (answer, rewrite, agent, judge, plan, verify) → Groq (gpt-oss-20b/120b) → Gemini → OpenRouter, all no-card free tiers. |
| Agent | LangGraph plan → search → answer → verify (claim-level self-check, `claim_check`). |
| Conversation | `services/conversation.py`: small talk, follow-up condensing, opinion sections. First-turn prompts byte-identical to the benchmarked ones. |
| Safety | Injection fence + output guard (`injection.py`), daily limits (`limits.py`, `UsageCounter`). |
| Data | SQLite (`Document`, `ChatSession`, `Message`, `UsageCounter`, `RAGSettings`), snapshotted to a private HF dataset repo (`persistence.py`). |
| Interfaces | REST, streaming chat, MCP (Streamable HTTP at `/mcp`, stdio). |
| Quality | 54-question benchmark (retrieval + answer evals), red-team suite, CI, answer eval on GitHub Actions, Langfuse tracing, MLflow tracking. |

## 2. Target architecture

```mermaid
flowchart LR
  subgraph Client["Browser (Vercel app + extension)"]
    UI[Next.js app]
    EXT[Browser extension<br/>side panel]
    VAD[Silero VAD<br/>(vad-web)]
    TTSB[Kokoro TTS<br/>(kokoro-js, WebGPU/WASM)]
    PDF[pdf.js viewer<br/>+ highlights]
    VIS[React Flow + ELK<br/>Recharts]
  end

  subgraph Space["HF Space (ZeroGPU host, FastAPI inside Gradio)"]
    API[FastAPI routers]
    CONV[Conversation layer<br/>M1 intent · condense · cache C3]
    RAG[Hybrid RAG]
    AG[LangGraph agent<br/>+ M2 verifier]
    ART[Artifact service<br/>brief · map · visuals · actions · quiz · audio]
    JOBS[Job runner<br/>+ quota governor]
    GPU["GPU gateway<br/>@spaces.GPU: VLM parsing (U1), TTS (S6), STT fallback"]
    CPUML[CPU models (ONNX)<br/>embedder · reranker · M1 · M2 · M4]
    DB[(SQLite + HF dataset snapshot)]
  end

  subgraph Free["Free external services"]
    GROQ[Groq: LLMs + Whisper]
    GEM[Gemini / OpenRouter fallback]
    LF[Langfuse]
    GHA[GitHub Actions<br/>evals · live eval R4 · deploy]
    HUB[HF Hub: our models + cards]
    KAG[Kaggle / Colab: training]
  end

  UI -->|REST + SSE| API
  EXT -->|REST + SSE| API
  UI --> VAD --> UI
  UI --> TTSB
  API --> CONV --> RAG & AG
  API --> ART --> JOBS --> GPU
  RAG & AG & ART --> CPUML
  RAG & AG & ART --> GROQ
  GROQ -.fallback.-> GEM
  API --> DB
  API --> LF
  GHA --> API
  KAG --> HUB --> CPUML
```

## 3. ZeroGPU: measured, not assumed

Spike run on 3 Dec 2026 on a private test Space (`cs-hug/documind-gpu-spike`), same setup as production
(Gradio 6.33, FastAPI mounted with `gr.mount_gradio_app`, uvicorn, Python 3.12).

| Question | Result |
|---|---|
| Hardware | **NVIDIA RTX PRO 6000 Blackwell, MIG slice 2g.48gb**: 48 GB VRAM, compute capability 12.0, torch 2.13 + CUDA 13.0 |
| Speed | **~172 TFLOPS** fp16 matmul (warm) |
| Host | 192 vCPUs visible; ~104 GB RAM shown on the Space page |
| Can a plain FastAPI route call a `@spaces.GPU` function? | **Yes.** No Gradio event needed. |
| GPU acquire overhead | ~0.2 s warm; ~1 s on the first call |
| How is quota charged? | **By actual GPU time**, not declared duration (30 calls declaring 30 s each = 15 min declared, all accepted on a 5-min quota). |
| Admission rule | A call is refused if its **declared** duration (×1.5 observed: 60 s → "90 s requested") exceeds the remaining quota. Keep `duration` tight. |
| Daily quota (free account) | **~5 min of GPU time**, refused after ~204 s of measured burn + 90 s headroom; resets 24 h after first use. Error type `ZeroGPUQuotaExceeded`. |
| Whose quota? | Calls with the owner's token counted against the owner's account. Anonymous callers: measured 5 Dec 2026 (below). |
| Anonymous visitors (measured 5 Dec 2026, temporary public Space `cs-hug/documind-gpu-probe`, deleted after) | Hugging Face's proxy attaches the caller's `x-ip-token` to **every** request reaching the Space, Gradio endpoint or plain FastAPI route alike, and ZeroGPU charges that caller. An anonymous IP was refused after **3 calls (~32 s)** with `ZeroGPUQuotaExceeded`: "You have exceeded your ZeroGPU runs limit. Authenticate with a Hugging Face token for more quota". The FastAPI route then failed the same way for that IP, while the owner's calls kept working. |
| GPU work with no request | A `@spaces.GPU` call from a background thread (after the request returned, or at startup) carries no `x-ip-token`: **615 s ran without refusal and the owner's quota was untouched** afterwards. This looks like a metering gap, not an allowance. |
| Startup gotcha | Gradio's SSR server must not take port 7860 from our own uvicorn, or the app crash-loops. The Space sets `GRADIO_SSR_MODE=false`, and since ZeroGPU can turn SSR on regardless, `app.py` also gives the Node renderer its own port (`node_port=PORT + 1`). Not `ssr_mode=False`: ZeroGPU then stops a Space with no `@spaces.GPU` function. |

**Design consequences**

1. **GPU is for bursts and precompute**, not for every chat turn: VLM page parsing at upload (U1), audio
   overview synthesis (S6), Whisper fallback when Groq's audio quota is out. Training never runs here.
2. **Budget ≈ 5 GPU-minutes a day** on the owner's account. At ~1 s per page for a small VLM that is ~300
   scanned pages a day; Kokoro on GPU synthesises many minutes of audio in seconds.
3. **Every GPU path has a CPU or API fallback** (RapidOCR on CPU for U1, Kokoro on CPU for S6, Groq Whisper
   for STT). The quota governor (§5.3) decides before calling.
4. **Decision (5 Dec 2026, from the measurement): GPU work runs server-side, in background jobs, never inside a
   visitor's request.** In a request it would spend the visitor's 3 anonymous runs a day (useless for a
   multi-page document); per-visitor calls through `@gradio/client` have the same 3-run limit, so that option is
   dropped. Background jobs are not metered today, but DocuMind doesn't rely on that: its own governor caps GPU use
   at the owner's documented ~5 GPU-minutes a day, `ZeroGPUQuotaExceeded` is handled (the job falls back to the
   CPU path), and every GPU feature has a CPU fallback.

## 4. Non-negotiable engineering rules

1. **Frozen prompts.** `tests/test_conversation.py` keeps asserting the 54 benchmark questions produce
   byte-identical first-turn prompts in every existing response mode. New behaviour = new mode or new
   pipeline version (`PIPELINE="v3"` …) with its own eval run, never an edit of a frozen prompt.
2. **No tuning on benchmark or test sets.** Training and model selection use separate train/validation data
   built from documents outside `evals/benchmark/corpus`. The benchmark is used once per model, at the end.
3. **Grounded artifacts.** Every generated artifact goes through the same contract (§5.2): schema →
   citations required → verifier (M2) → output guard. Elements without support are dropped, not shown.
4. **₹0.** No dependency on a paid tier. Each external call has a free-tier budget in the quota governor.
5. **Graceful degradation.** Every feature defines its fallback and the note the user sees.
6. **Same safety surface.** Retrieved text is fenced in every new prompt; every new model output (labels,
   TTS text, quiz text, actions, share pages) passes the output guard.

## 5. Cross-cutting components (Phase 0)

### 5.1 Artifact store and jobs

One table for everything generated per document, so briefs, maps, quizzes and audio are cached, shareable and
regenerable.

```text
DocArtifact
  id            str (uuid)
  doc_id        str  (FK Document.id, cascade delete with files)
  kind          str  brief | glossary | map | visual | chart | actions | quiz | audio | contradictions | template:<name>
  params_hash   str  hash of (kind, params, pipeline version, model ids)  -> cache key
  status        str  queued | running | ready | failed
  payload       JSON validated by the kind's schema
  file_path     str? audio files, rendered images
  models        JSON which models produced it (for the Models page and debugging)
  created_at, updated_at
```

- `services/jobs.py`: a small in-process job runner (thread pool, bounded) with status polling
  (`GET /api/artifacts/{id}`) and SSE progress for long jobs. No new infrastructure.
- Artifacts are included in the HF dataset snapshot (`persistence.py`) like documents.

### 5.2 Structured generation contract (`services/structured.py`)

```text
generate(kind, schema, prompt, passages) ->
  1. LLM call in JSON mode (role chosen per kind), fenced passages, citation numbers required per element
  2. parse + pydantic validation; one repair retry with the validation error; then fail cleanly
  3. drop elements whose citations are missing or out of range
  4. verify each element's claim against its cited passage with M2 (LLM verifier until M2 ships)
  5. output guard on all strings (injection, links, leaks)
  6. store as DocArtifact with models + timings; trace in Langfuse
```

Every visual, quiz, action and audio script uses this path, which is what makes "every node cites" true.

### 5.3 Quota governor (`services/quota.py`)

Extends `UsageCounter` with per-day budgets for each free resource and a `can_spend(resource, amount)` check
before expensive calls.

| Resource | Free limit (as of Dec 2026; re-check) | Budget rule |
|---|---|---|
| Groq chat tokens | per-model daily caps (e.g. ~200K/day for gpt-oss-120b) | Interactive chat first; artifacts and live eval take what's left; fall back to Gemini/OpenRouter |
| Groq Whisper | 28,800 audio-seconds/day, 2,000 requests/day, 20 req/min, 25 MB/file | Per-client daily cap; GPU Whisper fallback, then browser-only notice |
| ZeroGPU | ~5 GPU-min/day (owner) | U1 and S6 only; CPU fallback |
| Langfuse cloud (hobby) | monthly event cap | Sample traces when near the cap |
| GitHub Actions | free for public repos | Nightly jobs stagger with the answer-eval workflow |
| Kaggle | ~30 GPU-h/week | Training only |

### 5.4 Feature flags

`config.py` flags (env) per feature (`FEATURE_VOICE`, `FEATURE_MAP` …) plus `/api/features` so the web app
hides what the backend can't serve. Lets each feature ship dark, then go live.

## 6. Feature designs

### T1 Voice mode

- **Capture:** `getUserMedia({audio: {echoCancellation, noiseSuppression, autoGainControl}})` →
  `MediaRecorder` (webm/opus) → `POST /api/voice/transcribe` (multipart, ≤ 25 MB, ≤ 60 s per utterance).
- **STT:** Groq `whisper-large-v3-turbo` (returns text + detected language). Fallback: Whisper on ZeroGPU,
  then a "voice unavailable today, type instead" note.
- **Answer:** the transcript goes through the normal chat endpoint with `response_mode="spoken"`, a **new**
  mode: shorter sentences, no markdown tables, citations kept as `[n]` in text but rendered on screen. The
  frozen modes are untouched.
- **TTS:** `kokoro-js` (Kokoro-82M, Apache-2.0) in a Web Worker, WebGPU when available, else WASM. The
  streamed answer is split into sentences; each sentence is spoken as soon as it completes. `[n]` becomes
  "(page N)" in the spoken text only. Model (~80–300 MB depending on dtype) is downloaded once with a
  progress bar and cached; fallback: the browser's `speechSynthesis`.
- **UI:** mic button in the composer, live waveform, transcript bubble (editable before send in push-to-talk).

### T2 Hands-free conversation

- `@ricky0123/vad-web` (Silero VAD, ONNX in the browser) detects speech start/end; end of speech → upload the
  utterance → answer → speak → listen again.
- **Barge-in:** VAD speech-start while TTS is playing stops playback and aborts the stream (AbortController).
- Echo: rely on browser AEC + pause VAD sensitivity during the first 300 ms of each TTS sentence.
- Small talk ("thanks", "bye") is answered by the conversation layer; "bye" ends the hands-free loop.

### T3 Voice parity benchmark

- `evals/voice/`: synthesise the 54 questions with Kokoro in several voices and speeds, add noise at 3 SNR
  levels, transcribe with the production STT, then run the **same `balanced` pipeline** on the transcripts.
- Report: word error rate, and correctness/groundedness difference vs the typed run, with paired bootstrap CIs.
  The spoken mode's own quality is judged separately on a new set (it has a different prompt).

### T4 Hindi and Hinglish

- **Detect:** Whisper's language for voice; for text, script detection (Devanagari) + M1's language head for
  romanised Hinglish.
- **Retrieve in English:** the `rewrite` role translates/condenses the question to English for retrieval
  (documents are English in 2.0).
- **Answer in the user's language:** a language rule is appended (new pipeline version; first-turn English
  prompts unchanged). Citations and passages stay original.
- **TTS:** Kokoro has Hindi voices in its Python package; if `kokoro-js` lacks them, Hindi audio is
  synthesised server-side (CPU, or GPU when budget allows) or by the browser's `hi-IN` voice. Verify in the
  Phase 2 spike.
- **Eval:** `evals/hindi/`: the 54 questions translated (LLM draft + manual check), parity report like T3.

### S1 Document brief (+ glossary for U2)

- Generated after ingestion as a `DocArtifact(kind="brief")` through the structured contract: summary (5–8
  sentences, cited), key numbers (value, label, citation), outline (headings → page), 4 suggested questions
  (filtered: must retrieve a passage above a rerank threshold), glossary terms (term, definition, citation).
- Long documents: map-reduce over sections with the small model; cost capped by the quota governor.

### S2 Original document with highlights

- Store per-chunk character offsets and page at ingestion (`chunk_spans` in the FAISS sidecar JSON; backfill
  job for existing documents).
- Web: `pdfjs-dist` viewer in the evidence panel (lazy-loaded); highlight by locating the chunk text in the
  page's text layer (normalised whitespace, fuzzy fallback with the existing `text_match` logic). DOCX/TXT
  show the text view with the same highlight.

### S3 Map this document (knowledge graph)

- Candidates: entities from M4 (GLiNER) per chunk; relations proposed by the LLM per chunk window with
  citations; merge duplicate entities (normalised name + embedding similarity).
- Schema: `nodes[{id, label, type, cites[]}]`, `edges[{source, target, label, cites[]}]`, communities for
  colour (Louvain on the graph, CPU).
- Verify each edge sentence with M2; drop unsupported. Size caps (e.g. 60 nodes) with "show more".
- Render: `@xyflow/react` + `elkjs` layout; click → evidence panel opens the passage (S2). Export PNG/SVG.

### S4 Visual answers

- M1 routes visual intents (flowchart, timeline, comparison, hierarchy). One schema per type, e.g.
  `flow{steps[{id, text, cites}], links[{from, to, label}]}`, `timeline{events[{date, text, cites}]}`,
  `table{columns, rows[{cells, cites}]}`.
- Rendered natively (React Flow / custom timeline / table); also exported as Mermaid text for portability.

### S4+ Visuals 2: diagrams, generated pages, images (8 Dec 2026)

Answers that are *made*, the way Claude, ChatGPT and Gemini make them, but every part traceable and checked.

- **Diagrams** (`services/visual.py`, kind `diagram`): a scene of groups → boxes (`{id, title, detail, cites}`)
  and links (`{from, to, label, says, cites}`; `says` is the sentence that gets checked), with a layout:
  `layers | columns | tree | mindmap`. A layout the user names wins over the model's pick. Boxes and links go
  through the structured contract (uncited dropped, M2/LLM check, unsupported dropped); empty groups, duplicate
  ids and dangling links are removed; fewer than 3 boxes falls back to text. Visual answers retrieve at least 8
  passages (`VISUAL_TOP_K`): with 5, diagrams came out thin.
  - Drawn by the web app (`components/visual/scene-view.tsx`): plain HTML boxes, measured, then SVG arrows;
    arrows that skip a layer route round the margin; a dashed arrow only shows layer order when the model
    stated no link between neighbouring layers. Hover lights a box's connections; every box and arrow label opens
    its passage. Export: 2× PNG with a "From the document, pages …" footer, SVG, Mermaid (flowchart with
    subgraphs, or `mindmap`).
  - **Editing by follow-up**: right after a diagram, "add …", "remove …", "rename …" revise it: the diagram's own
    passages come first in their old order (its citations keep their numbers), then newly retrieved ones, up to
    10; the current scene goes to the model as data; everything is re-checked. "Make it a tree" / "as a mind map"
    only change the layout: no model call. The web app offers one-click "Redraw as" buttons.
- **Generated pages** (`services/page_maker.py`, artifact kind `page`): "make me an explainer / report /
  infographic / study sheet / walkthrough". 16 passages (topic matches + a spread over the document) → the
  `create` role (gpt-oss-120b first) writes one HTML document with `data-cite` on every fact → **checked**: each
  cited element's text (short items with their section heading) through `verify_statements`; unsupported removed,
  partial marked; uncited paragraphs/list items/cells of 8+ words removed → **locked down**: no external resource
  of any kind, a CSP meta with `default-src 'none'`, DocuMind's theme variables and a citation bridge added.
  - Served by the API, never in the web app's origin: `POST /api/artifacts/{id}/view` gives a signed link (HMAC,
    1 h); `GET /api/pages/{id}?t=` returns it with `Content-Security-Policy: sandbox allow-scripts allow-modals;
    default-src 'none'; connect-src 'none'; … frame-ancestors <web origins>`. The web app frames it with
    `sandbox="allow-scripts allow-modals"` and accepts only a citation click from that frame. (A `srcdoc` frame
    would inherit the app's nonce CSP and block the page's scripts; a blob URL would run in the app's origin.)
  - Follow-ups like "make it shorter" make version n+1 from version n (same passages; the page goes back to the
    model without DocuMind's additions; the illustration is kept by reference). Every version stays in the chat.
- **Images** (`services/illustrate.py`, artifact kind `illustration`, feature `page_images`, **off by default**):
  FLUX.1-schnell on Cloudflare Workers AI first (free plan, 10,000 neurons a day; a call past that fails, never
  bills), then ZeroGPU, then Hugging Face's inference service. Workers AI takes no size, so its square picture is
  centre-cropped to 1024x576 here. A page's picture is prompted from its title only (never passages), turned into a
  lowercase idea so the model doesn't letter it; a chat picture from the user's words; both are screened and wrapped
  in a fixed neutral style. Before the crop, the OCR reads the square: a picture with made-up words is drawn again
  (up to 3 tries, then the next provider). The output goes through an
  NSFW classifier (Falconsai/nsfw_image_detection; for Cloudflare as ONNX on the CPU, `services/image_safety.py`,
  failing closed); quota `images` 40/day.
  Always labelled "AI illustration, not from the document". On since 30 Dec 2026 (Cloudflare).
- Measured: `evals/visuals` (diagrams: built, size, judged support; pages: facts kept, judged support, lockdown
  audit). Numbers in §13.

### S5 Charts from the document's numbers

- Extract `(entity, measure, value, unit, period, cite)` tuples with the structured contract; **reject any
  value whose digits don't appear verbatim in the cited passage** (string check, not LLM).
- Chart type chosen by shape (time series → line, categories → bar); Recharts; every bar's tooltip shows the
  passage.

### S6 Audio overview

- Script: two speakers, 3–5 minutes, structured contract with a citation per line, verified by M2.
- Synthesis: Kokoro (Python) on ZeroGPU in one `@spaces.GPU(duration≈30)` call; fallback Kokoro on CPU in a
  background job. Output MP3 as a `DocArtifact` file; player with a synced, cited transcript.
- **As built (7-8 Dec 2026):** Kokoro-82M int8 through kokoro-onnx on the **CPU** in a background job, not on ZeroGPU:
  its ~5 GPU-minutes a day are kept for reading scanned tables and charts (U1), and the CPU is fast enough. The
  verified unit is an exchange (the host's question + the guest's cited answer), kept or dropped together so a
  dropped claim never leaves a question hanging; intro and outro are fixed text with no facts; nothing is synthesised
  unless the checker ran. Model files are downloaded once and checked against pinned SHA-256. kokoro-onnx's
  phonemizer (espeak-ng) is GPL-3: it runs on the server and isn't distributed with DocuMind, which stays MIT.

| S6 measured (`python -m evals.audio.run`, 3 benchmark docs, 8 Dec 2026) | Result |
|---|---|
| Length | 3.5 / 4.2 / 5.0 min (464 / 512 / 600 words), target 3-5 min. A first run that only asked to "aim for 450-650 words" gave 2.7-3.1 min (~350 words); the prompt now asks for 10-12 exchanges of 3-4 sentences |
| Verification | 10 / 10 / 11 exchanges kept; 2 unsupported dropped in one document |
| Speech accuracy | Groq Whisper's transcript of the MP3 vs the script: WER 3.8% / 2.1% / 0.65% (numbers and names read correctly) |
| Speed | synthesis 0.42-0.46x real time on a laptop CPU (a 4-minute overview in under 2 minutes) |

### U1 Scanned PDFs, tables and charts

- At ingestion, classify pages: text layer present vs image-only/low-text, and detect figures/tables.
- Image pages → rendered with PyMuPDF → VLM on ZeroGPU: a document-conversion model (candidate:
  IBM Granite-Docling-258M, Apache-2.0) for text + tables as Markdown; a general VLM for figure/chart
  descriptions (candidates: Qwen2.5-VL-7B or SmolVLM2, licence checked before use). Batched per document.
- Output chunks carry `chunk_type` (text, table, figure) and page; figures get a caption chunk.
- CPU fallback: RapidOCR (ONNX) for text only; the UI notes "charts not described today".
- Eval: `evals/scanned/`: benchmark-corpus documents rendered to images, then the same questions; report
  ratio vs the born-digital score.

### D1 Actions and deadlines

- Structured contract: `items[{kind: obligation|deadline|todo, text, who?, due?, cites}]`; dates normalised
  with the document's own date as reference (`dateparser`), ambiguous dates flagged, not guessed.
- `.ics` export generated server-side (one VEVENT per dated item, description includes the passage).

### D2 Templates

- A template = (agent plan of sub-questions, output schema, renderer). Stored as YAML in
  `services/templates/`. Runs through the LangGraph agent with self-check; output saved as an artifact.
- Initial set: contract review (parties, term, payment, termination, risks), paper digest (question, method,
  results, limits), meeting notes → actions, policy summary.

### D3 Export and share

- Export: Markdown built server-side (answer + numbered sources with page and passage); PDF via the browser's
  print stylesheet (no server PDF engine).
- Share: `ShareLink{id (128-bit random), session_id, client_id, created_at, revoked}`; `/share/[id]` is a
  read-only Next.js page; revocation deletes the row. Shared content passes the output guard again.

### D4 Browser extension

- Manifest V3, side panel; content script extracts readable text (Mozilla Readability) or detects a PDF URL
  and fetches it; uploads through the existing upload endpoint under the user's client ID (or account, A1).
- **YouTube:** on a video page, the content script reads the transcript the page already loads (captions
  track) and uploads it with timestamps as "pages", so citations jump to the moment in the video. This avoids
  server-side fetching, which YouTube often blocks from cloud IPs.
- **Pairing:** Settings in the web app shows a short code that links the extension to the same client ID,
  so documents appear in both.
- Citations: scroll to the passage on the page via text fragments (`#:~:text=`) or in-page highlight.
- Permissions: `activeTab`, `sidePanel`, `storage`; host permission only for the API (built: `scripting` added, see section 13).
- **Distribution at ₹0:** Microsoft Edge Add-ons and Firefox Add-ons are free to publish; the Chrome Web Store
  charges a one-time developer fee, so for Chrome we ship the ZIP on GitHub Releases (load unpacked).

### D5 Import from a link

- `POST /api/documents/import-url {url}`. Server-side fetch with an **SSRF guard**: http/https only, DNS
  resolved and private/loopback/link-local ranges refused (re-checked after redirects), 10 s timeout, 20 MB cap,
  content-type allow-list.
- HTML → main text with `trafilatura` (Apache-2.0), keeping headings for the outline; PDF links go through the
  normal PDF ingestion. The source URL is stored on `Document` and shown in citations.
- Fetched content is untrusted like any upload: fenced, injection-scanned, output-guarded.

### D6 Import from Google Drive

- Web app loads the Google Picker with an OAuth token for the **`drive.file`** scope only (access to files the
  user picks; no Google app verification needed for this scope). Free Google Cloud project, no billing.
- The picked file ID + short-lived token go to `POST /api/documents/import-drive`; the backend downloads the
  file (Google Docs exported as PDF) and ingests it. The token is used once and never stored.

### A1 Optional sign-in and sync

- **Auth.js** in the Next.js app with Google and GitHub providers (free OAuth apps). The web app sends a signed
  JWT (shared secret, short expiry) to the API; FastAPI verifies it in a dependency that yields
  `owner = user_id or client_id`.
- Data model: `User{id, provider, provider_id, email_hash, created_at}`; existing tables gain `user_id`
  (nullable) next to `client_id`. Queries filter by `user_id` when signed in, else `client_id`.
- **Claim:** on first sign-in, all rows with this device's `client_id` get the `user_id` (one transaction).
  Further devices claim the same way.
- **Delete account:** removes rows, files, artifacts and share links; snapshot pruned on the next sync.
- Store no raw emails (hash only) and no provider tokens. CSRF: Auth.js defaults; API is token-based.
- Extension pairing (D4) becomes "sign in" when an account exists; pairing codes remain for anonymous use.

### R1 Feedback

- `Feedback{id, message_id, session_id, client_id, rating(+1/-1), reason, comment, created_at}`;
  `POST /api/feedback`; sent to Langfuse as a score on the message's trace.
- Quality page (in Benchmarks): rating trend, reasons breakdown, latest thumbs-down cases (text visible only
  to the owner's client ID; public view shows aggregates).
- Thumbs-down cases are exported to `evals/review/` for manual labelling; never added to the benchmark.

### R2 Partial answers and confidence

- No prompt change. After the answer: split the question into parts (M1 multi-part head or the agent's plan),
  check each part against the cited passages with M2 → "covered / not covered" chips under the answer.
- Confidence = calibrated function of max rerank score, citation coverage and verifier support; calibration
  fitted on a labelled set (isotonic regression), reported with a reliability diagram.

### R3 Contradiction and gap finder

- Numbers: extract numeric statements (S5 extractor) and check sums/percentages with the existing calculator.
- Statements: candidate pairs by embedding similarity across chunks (top-k per chunk), then M2 in
  contradiction mode; LLM confirmation only for the top candidates (quota-bounded).
- Gaps: outline promises ("see section 5", "risks are discussed below") vs headings found.
- Eval: documents with seeded contradictions (built outside the benchmark corpus).

### R4 Live evaluation

- Nightly GitHub Action: pulls a sample of yesterday's traces from Langfuse (answer + passages), judges
  groundedness with the pinned judge model, writes scores back to Langfuse and an aggregate JSON to the API
  (`/api/eval/live`). Publishes aggregates only.
- **As built (8 Dec 2026), changed for privacy:** the nightly Action (`.github/workflows/live-eval.yml`) only
  triggers the run (`POST /api/eval/live/run`, ADMIN_TOKEN) and then reads the public aggregates. Sampling and
  judging happen on the server from the answers in its database (`services/live_eval.py`), so no question, answer
  or passage text reaches the GitHub runner or its logs. Up to LIVE_EVAL_SAMPLE (20) of the previous UTC day's
  RAG/agent answers, with the full passages they were given; the benchmark's judge prompt without a reference
  answer; a "yes"/"partial" claim must quote its passage (claim_check.verify_claims, as in production). Stored:
  numbers only (`live_scores`: groundedness, citation accuracy and coverage, abstained, judge model). Scores also
  go to each answer's Langfuse trace (`live_groundedness`, `live_citation_accuracy`). `GET /api/eval/live?days=`
  serves daily aggregates; the Quality section on Benchmarks shows the trend (feature `live_eval`).

### C1 Suggested follow-ups

- One short call to the small model after the answer (role `rewrite`, ~150 tokens), skipped when the quota
  governor says no; candidates filtered by a quick retrieval check (must hit a passage above threshold).

### C2 Auto mode

- M1 → route: small talk → fixed reply; fact → RAG; multi-part/comparison → agent; visual → S4; summary →
  brief (S1). The route and reason are streamed in a `⟦route …⟧` marker and shown as a chip. User override
  persists per session.

### C3 Answer cache

- Key: `(doc_id, pipeline version, response mode, language)`; lookup by question embedding cosine ≥ 0.95
  **and** same normalised numbers/entities (prevents "Q3 revenue" hitting "Q4 revenue").
- First turns only (follow-ups depend on history). Invalidated on document delete/re-ingest. Marked "cached".

## 7. Models we train (M1–M4)

| ID | Base (candidate, licence) | Data | Training | Runtime | Metric |
|---|---|---|---|---|---|
| M1 intent | `intfloat/multilingual-e5-small` (MIT) + SetFit head | LLM-generated utterances per intent in English, Hindi, Hinglish from non-benchmark docs + ~400 hand-labelled; benchmark questions only as a final check | SetFit / LoRA on Kaggle | ONNX, CPU, < 20 ms | macro-F1 vs regex; 0 benchmark misroutes |
| M2 verifier | `cross-encoder/nli-deberta-v3-xsmall` or a DeBERTa-v3 NLI checkpoint (Apache/MIT) | (claim, passage, label) pairs labelled by the LLM verifier on non-benchmark docs + a 200-pair human-checked test set | Full fine-tune on Kaggle | ONNX, CPU | agreement with LLM, F1 on human set, latency |
| M3 retrieval | `all-MiniLM-L6-v2` (current, Apache) | synthetic question–passage pairs from public docs outside the benchmark corpus; hard negatives from BM25 | MultipleNegativesRanking loss | ONNX, CPU (drop-in) | recall@5, MRR on validation; benchmark once at the end |
| M4 entities | `urchade/gliner_multi-v2.1` (Apache) zero-shot; fine-tune only if precision is low | labelled sample from our docs | optional | ONNX/CPU | precision/recall on labelled sample |

**M3 as built (8 Dec 2026):** 888 (question, passage, BM25 hard negative) triples from 12 training-corpus documents,
two questions per passage by vetted LLMs (one specific, one in everyday words avoiding the passage's terms);
MultipleNegativesRankingLoss, 3 epochs on a Kaggle T4 (23 s); ONNX export identical to PyTorch (max cosine drift 1e-7).
Validation: 146 questions on 3 held-out documents, searched over all 1,364 of their chunks.

| M3 measured | Base all-MiniLM-L6-v2 | M3 |
|---|---|---|
| Dense recall@5 / MRR@10, held-out docs | 53.4% / 0.403 | **64.4% / 0.477** |
| App search (dense + BM25 + rerank) recall@5, held-out docs | 72.6% | 74.0% (diff +1.4 pts, 95% CI [0.0, +3.4]) |
| Benchmark once, production config Hit@1 / Hit@5 / MRR@5 | 0.88 / 0.98 / 0.92 | 0.88 / 0.98 / 0.92 |
| Benchmark once, dense only Hit@1 / Hit@5 | 0.46 / 0.83 | 0.65 / 0.88 |

Decision: **base model stays the default.** The reranker recovers what M3 adds to dense search, so production search is
unchanged, and switching embedders means re-indexing every stored document. M3 is available with `EMBED_MODEL`
(Hub `cs-hug/documind-retrieval` once published) for dense-only use; `evals/benchmark` takes `BENCH_INDEX_DIR` and
stamps indexes with the embedder.

Pipeline: notebooks in `training/` (data generation, training, ONNX export, eval), experiments tracked with
the existing MLflow tracker, models pushed to the Hub under `cs-hug/` with model cards (data, metrics vs
baseline, limits, licence). The backend downloads pinned revisions at startup (same as today's models).

## 8. API additions (summary)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/features` | Feature flags and quota status for the UI |
| POST | `/api/voice/transcribe` | Audio → text + language (T1, T2, D4) |
| POST/GET | `/api/documents/{id}/artifacts/{kind}` | Create or fetch brief, map, visual, chart, actions, quiz, audio, contradictions, template runs |
| GET | `/api/artifacts/{id}` (+ `/events` SSE) | Job status and progress |
| GET | `/api/documents/{id}/actions.ics` | Calendar export (D1) |
| GET | `/api/documents/{id}/chunks/{n}/span` | Page + character span for highlights (S2) |
| POST | `/api/feedback` | Thumbs + reason (R1) |
| GET | `/api/quality` | Feedback + live eval aggregates (R1, R4) |
| POST/DELETE | `/api/share` · `/api/share/{id}` | Share links (D3) |
| GET | `/api/share/{id}` | Public read-only payload |
| GET | `/api/export/{session_id}.md` | Markdown export (D3) |
| POST | `/api/pair/start` · `/api/pair/claim` | Pairing code → client ID (D4; built path) |
| POST | `/api/documents/import-text` | Text captured by the extension, with page breaks and video times (D4) |
| POST | `/api/documents/import-url` | Import a web page or PDF link (D5) |
| POST | `/api/documents/import-drive` | Import a picked Google Drive file (D6) |
| POST/DELETE | `/api/account/claim` · `/api/account` | Claim device data; delete account and data (A1) |
| GET/POST/DELETE | `/api/account` · `/api/account/links` · `/api/account/links/{id}` | Who is signed in; device keys for the extension and assistants; unlink (A1) |
| GET | `/api/models` | Models page data (M5) |
| — | `/api/chat` | gains `response_mode="spoken"`, `language`, `mode="auto"`; streams `⟦route⟧`, `⟦followups⟧`, `⟦coverage⟧` markers |

MCP: expose `get_brief`, `get_actions`, `map_document` as tools once stable.

## 9. Web app additions

- Libraries: `pdfjs-dist`, `@xyflow/react` + `elkjs`, `recharts`, `kokoro-js`, `@ricky0123/vad-web`,
  `@gradio/client` (only if per-visitor GPU is adopted). All lazy-loaded per feature to keep first load small.
- New surfaces: document home (brief, outline, map, actions, study tabs), voice composer and hands-free
  overlay, PDF viewer in the evidence panel, Quality page, Models page, share page, extension pairing in
  Settings.
- Every new screen: both themes, keyboard paths, screen-reader labels, mobile layout.

## 10. Testing and evaluation

| Level | What |
|---|---|
| Unit | Schemas, citation dropping, number string-check, date normalisation, cache keys, quota governor, route mapping |
| Contract | Every artifact kind: invalid LLM JSON → repaired or failed cleanly; uncited elements removed; output guard applied |
| Regression | Frozen-prompt test (existing); benchmark retrieval eval in CI; full answer eval per pipeline version |
| Feature evals | `evals/voice`, `evals/hindi`, `evals/scanned`, `evals/maps`, `evals/actions`, `evals/router`, `evals/verifier`, `evals/cache` — each writes a results JSON shown on the Benchmarks page |
| UI | Puppeteer runs in both themes per feature (existing `ux-check` approach), no page errors |
| Red team | Injection suite extended to new outputs (map labels, TTS text, actions, share pages, extension-fetched pages) |

## 11. Observability

- Langfuse: one trace per user action (answer, artifact job, voice turn) with spans per model call; feedback
  and live-eval scores attached.
- `/health` gains quota status and GPU availability; the Settings page shows "today's free capacity".

## 12. Risks and open questions

| Risk | Mitigation |
|---|---|
| ZeroGPU quota (5 min/day) or attribution changes | Precompute-only use, CPU fallbacks, governor; per-visitor Gradio path as plan B |
| Groq daily token caps with more features | Governor priorities; small model for artifacts; caching artifacts; Gemini/OpenRouter fallback |
| `kokoro-js` size and Next.js integration issues | Web Worker, CDN model files, progress UI, `speechSynthesis` fallback |
| Hindi TTS quality in the browser | Server-side Kokoro Hindi voices; browser `hi-IN` voice fallback |
| LLM JSON reliability | JSON mode + pydantic + one repair retry + clean failure |
| Mobile Safari audio/mic quirks | Push-to-talk default on iOS; hands-free behind a feature check |
| Extension store fees | Edge and Firefox stores (free); Chrome via GitHub release ZIP |
| SSRF through URL import | Resolve-then-check IP ranges, re-check on redirects, size/time caps, tests with internal addresses |
| Auth mistakes (data leaking between owners) | Single owner dependency used by every query; tests that cross-owner access returns 404 |
| Scope (≈ 30 features) | Phased plan with P0/P1/P2; each phase ships on its own |

Open questions to settle in the named phase: anonymous ZeroGPU quota on the real Space (Phase 6); Kokoro
Hindi voices in the browser (Phase 2); VLM choice and licence for figures (Phase 6); whether M3 beats the
current embedder enough to ship (Phase 7).

## 13. Build notes: what changed from this design, and why

The plan is a floor, not a ceiling: these are the places where building showed a better way. Each was tested
like the rest.

### Phase 0 and 1 (built 4 Dec 2026)

| Area | Design said | Built | Why |
|---|---|---|---|
| Answer ids | a new `⟦message⟧` marker | `message_id` inside the existing `⟦trace⟧` marker | Older web apps ignore an extra field but would print an unknown marker as text, so deploy order doesn't matter |
| Feature flags | flags off until launch | finished features default **on**; flags registered at import | The web app hides anything the backend doesn't list, which already makes deploy order safe. A flag registered lazily was invisible to `/api/features` (caught in UI testing; now a regression test) |
| C1 follow-ups | marker in the answer stream | `GET /api/chat/messages/{id}/followups`, computed after the answer and cached on the message | The answer finishes 1-2 s sooner, and old web apps are unaffected |
| C1 after a refusal | nothing | **"Try instead" suggestions**: related questions the document does answer | A refusal is exactly when a reader needs a way forward ("no dead ends") |
| S1 outline | model-derived | the PDF's own bookmarks when present, model-derived otherwise | Exact and free |
| S1 long documents | map-reduce | map-reduce, plus terms and numbers found per section **verified and added** to the glossary and key numbers | The final step re-reads ~30 passages, which dropped most terms the document defines |
| S1 key numbers | cited | cited, verbatim in the passage, and not bookkeeping (versions, section/table/tier numbers) | The model offered "Section number = 4." and "Version 2.0"; rules, not prompts, keep them out |
| Artifact progress | SSE | SSE **and** a `progress` field for polling clients | Browsers' EventSource can't send the client-id header that private documents need |
| Missing artifact | 404 | `null` (200) | "Not generated yet" is a normal state; a 404 logged a console error on every first open |
| S2 highlights | match chunk text in the text layer | `lib/pdf-match.ts`: letters-and-digits normalisation, exact → anchors → partial; spans kept for TXT/DOCX | Same code runs in the browser and in the eval (**228/228** corpus passages located exactly) |
| S2 viewer | in the evidence panel | a side sheet opened from evidence cards, brief page references and the outline; gated by a `viewer` flag | Works the same on mobile; older backends fall back to opening the file |
| D3 share | snapshot | live, read-only view of the conversation, guarded again, `noindex`; revoked on turn-off, chat delete or 7-day retention | Revocation is real (the link 404s at once) and nothing stale lingers |
| D3 PDF | print stylesheet | a print view (`/print/[session]`) using the same document layout as the share page, printed in the light theme | The PDF carries the sources under each answer, and dark mode doesn't print light-on-white |

### Measured (feature evals added in Phase 1)

| Eval | Result | Target |
|---|---|---|
| `evals/followups` | 27/27 suggestions answerable (3 runs: 79/81 = 97.5%), 6 recovery suggestions all answerable | ≥ 90% |
| `evals/brief` | every sentence/number/term cited; numbers verbatim; 12/12 starter questions answerable | every key number cites |
| `scripts/eval-highlight.mts` (web app) | 228/228 passages located exactly in pdf.js text | ≥ 95% |
| Frozen benchmark prompts | unchanged (guard test, 54 questions × 3 modes) | unchanged |

### Phase 2: talk (built 4 Dec 2026)

| Area | Design said | Built | Why |
|---|---|---|---|
| Spoken answers (T1) | Kokoro in the browser, `speechSynthesis` as fallback | **Browser voices by default**; Kokoro as an opt-in "Natural voice" in Settings (Web Worker, kokoro-js from the jsDelivr CDN, model from the HF CDN) | Spike: kokoro-js has English voices only; ~92 MB download; on the CPU (WebAssembly) it synthesises at about real time or slower, which can't start a live answer within 2.5 s. Browser voices are instant and include Hindi |
| Natural voice on CPU | n/a | used for Read aloud only; live answers use it only on WebGPU | Measured 13 s for a 2 s sentence on WebAssembly under load |
| `spoken` mode | new template | `voice: true` uses the existing `concise` template plus a spoken-style rule (short, no tables or lists, symbols as words); frozen prompts untouched | Same effect, no new template |
| Speaking while streaming | sentence by sentence | sentences, plus a clause break (comma) once ~90 characters are pending | A model that writes one long sentence took 23 s to first audio; with clause breaks 1.5-1.7 s |
| Hands-free (T2) | Silero VAD, barge-in | `@ricky0123/vad-web` (Silero v5, ONNX Runtime wasm), assets self-hosted in `/vad` and loaded only when hands-free starts; barge-in stops speech and aborts the stream; callbacks guarded so an ended conversation can't revive | Verified with a fake microphone in Edge and Chrome; VAD loads and listens in Firefox |
| STT fallback | Whisper on ZeroGPU | Groq `whisper-large-v3-turbo` then `whisper-large-v3`; GPU fallback moved to Phase 6 with the other GPU work | Groq's two models have separate limits; GPU work is grouped |
| Hindi detection (T4) | script + classifier | any Devanagari = Hindi; two+ common Hindi words in Latin script = Hinglish (M1 will replace it) | A share-of-letters rule missed 9/54 real code-mixed Hindi questions ("GOVERN function किन areas को address करता है?") |
| Hindi answers | language rule | language rule + fixed refusal sentences per language (recognised by the follow-up and agent-retry logic and the web app) + Hindi/Hinglish small talk | Refusals stay machine-detectable in every language |
| Document-aware speech-to-text | not planned | **Added**: `services/vocabulary.py` takes the open document's distinctive terms (codes like `GV.RR-01`, `MEASURE 2.11`, acronyms, recurring names) from its indexed text and passes them to Whisper as a prompt; the web app sends `doc_id` with each recording (only documents the caller can see are used). No LLM call, cached per document | The first voice eval showed answers losing accuracy on misheard identifiers ("GOVERN 4.2" → "Govn 4.2", "SOC 2 Type II" → "SOC II Type Roman II") even where retrieval survived |
| Hindi voices | verify kokoro-js | browser `hi-IN` voices; if the device has none, say so instead of reading Devanagari with an English voice | kokoro-js can't speak Hindi; kokoro-onnx (Python) can, used for the eval audio |

| Measured | Result | Target |
|---|---|---|
| Time to first audio, English (end to end, browser) | **1.5-1.7 s** (Edge, Chrome) | < 2.5 s |
| Time to first audio, Hindi (warm) | **1.8-2.5 s** | < 2.5 s |
| Speech-to-text (`evals/voice`, 54 questions x 4 Kokoro voices) | **98.4%** of words right clean, **97.6%** with white noise at 10 dB SNR (without document terms: 97.9% / 96.4%); 90.7% of clean questions word-for-word; median 0.44 s | n/a |
| Effect of document terms on word errors (paired per question, `results-en.json` vs `results-en-nobias.json`) | **−27%** clean (WER 2.14% → 1.57%, CI −1.15 to −0.08 pts), **−34%** noisy (3.55% → 2.36%, CI −1.97 to −0.46 pts): **both real**. Better on 7/18 questions, worse on 1/5 (mostly punctuation/spelling; one real side effect: "GOVERN" heard as "GVN" once in 216 clean clips, from the CSF's GV codes; not tuned away because these are benchmark questions) | n/a |
| Answers, spoken vs typed, on questions whose transcript changed | with document terms: 8 questions, 70.8% vs 75.0% (−4.2 pts, CI −12.5 to 0, within noise); without: 12 questions, 63.9% vs 79.2% (−15.3 pts, CI −33 to 0) | within 3 points of typed (retrieval met; answers within noise) |
| Retrieval, spoken vs typed (with document terms) | Hit@1 0 clean / +0.5 noisy, Hit@5 0 / 0, MRR −0.2 / +0.2: **all within noise** (without: Hit@1 −1.0 / +1.0, Hit@5 −0.5 / 0) | within 3 points |
| Hindi / Hinglish detection | **54/54** each; English benchmark questions 54/54 stay English | n/a |
| Retrieval, Hindi / Hinglish vs English (`evals/hindi`) | Hit@1 −4.2 / −2.1 pts, Hit@5 0 / 0, MRR −2.7 / −1.7: **all within noise** | parity published |
| Answer language | **100%** Hindi, **100%** Hinglish | ≥ 95% |
| Answer correctness, Hindi vs English (same judge, same run) | **92.7% vs 95.8%** (−3.1 pts, 95% CI −8.3 to 0, within noise) | within 5 points |
| Refusals in the user's language | 5/6 Hindi, 5/6 Hinglish (the sixth, "which cloud provider", gets an honest partial answer: one provider, unnamed) | n/a |
| Browsers | Edge, Chrome: full voice loop; Firefox: recording, transcription, speech synthesis and hands-free listening | Chrome, Edge, Firefox |

### Phase 3: learn I (built 4-5 Dec 2026)

| Area | Design said | Built | Why |
|---|---|---|---|
| Training compute | Kaggle notebooks | Scripts in `training/` that run on a free 6-core CPU (Kaggle/Colab GPU optional; the Kaggle CLI is set up for GPU-heavy models later) | M1 (e5-small, SetFit) trains in ~15 min and M2 (DeBERTa-xsmall) in ~20 min on CPU; the bottleneck is LLM quota for labels, not compute |
| Training data | LLM-generated from non-benchmark docs | Public-domain corpus (`training/corpus.py`): NIST privacy and incident response, IRS 501/970, Federal Reserve, US Constitution, NASA handbook and studies, Medicare, FEMA, FAR, two Gutenberg novels. The benchmark files are asserted absent | M1's first test showed questions about everyday documents (leases, novels, studies) taken for small talk when the corpus was all policy and tax |
| Teachers | LLM | Only vetted models (`gpt-oss-120b`, Gemini Flash-Lite; `gpt-oss-20b` last, the live app needs it) via `pin_models`; a run waits out per-minute limits and stops on daily limits, a token cap or repeated unusable replies, resuming from cache the next day | No weaker fallback model ever writes training data; the live app keeps its quota |
| M1 runtime | ONNX | e5-small body as ONNX with **only the embedding table int8** + a logistic-regression head as JSON (`services/intent.py`); rules fallback when the model isn't available | Full dynamic int8 lost 2.5 macro-F1 points (0.805 -> 0.780); embedding-only is lossless (0.809 then; 0.845 after the full-data retrain below), 182 MB instead of 471 MB, 5.6 ms per message |
| Small talk from the model | M1 class `smalltalk` | The canned reply only when the exact small-talk patterns agree | The model alone sent 33 of 240 answerable test messages ("why?", "Who is the landlord?") to small talk; with the guard, 0 |
| C2 summary route | brief | The brief's verified summary when it is ready **and** the whole document is asked about; a part ("summarise section 3") gets a detailed answer | A brief can't summarise a section |
| C2 visual route | S4 | Until S4: a structured text answer; with S4 (Phase 4): the drawn visual. Layout words are removed from the search ("put the risks in a table" searches "the risks") | Measured: the right passage reranked 0.015 with the layout words, 0.89 without |
| M2 integration | swap into the self-check | Sentence-level claims judged by M2; only unsure ones go to the LLM verifier (one batched call); "unverified" when the LLM is down (shown as "Not checked", never as supported). Also backs structured generation (briefs, maps, study) | Same quality bar as LLM-only, most claims without an LLM call |
| M2 base | DeBERTa NLI | Zero-shot NLI is never shipped: its "neutral" reads as our "partial", so "the company plans a Berlin office" (not in the passage) came out partial | Fine-tuned on the verifier's labels instead |
| M4 runtime | ONNX | GLiNER multi v2.1 exported with gliner's exporter, input preparation and span decoding reimplemented in numpy (21/21 passages identical to the library); **only the embedding table int8** | Quantising the encoder's MatMuls (any subset, per-channel or not; gliner's own `quantize=True` included) returns no entities: DeBERTa-v3 activations have outliers dynamic int8 can't represent |
| M4 precision | precision on a labelled sample | A named-entity filter (proper noun or acronym for names; a digit for amounts) on top of the model | Zero-shot GLiNER also tags generic nouns ("you", "individuals", "Banks") |
| Fixes found on the way | | `verify_statements` treated an unreadable verifier reply as "all unsupported" (would empty a brief); fast answers dropped the connection when every model was rate-limited | Both shipped on 5 Dec with tests |

| Measured | Result | Target |
|---|---|---|
| M1 macro-F1, hand-written test set (296 messages, EN/HI/Hinglish) | **0.845** vs rules 0.659 (+0.19, 95% CI +0.13 to +0.25); Hindi 0.84 vs 0.52, Hinglish 0.78 vs 0.57, after the retrain on the full data (the first run, on 60% of it, scored 0.809) | beats rules |
| M1 latency / size | 5.6 ms median on CPU, 182 MB | < 20 ms |
| M1 benchmark routing | 4 of 54 questions routed to the agent instead of a fast answer after the retrain (5 before); none away from answering | 0 misroutes (strict count reported as is) |
| Answerable messages that got no answer (canned small talk) | 0 / 240 with the guard (33 without) | 0 |
| M4 precision (held-out, hand-judged) | **68%** after the filter (raw 34%), 44/46 correct entities kept | reported |
| M2 teacher vs human (72 hand-labelled pairs so far) | the LLM verifier agrees with a human on 89% (it labels "core right + invented detail" as no, and made 2 outright errors) | context for M2's agreement |

### Phase 4: see (built 5 Dec 2026)

| Area | Design said | Built | Why |
|---|---|---|---|
| S3 nodes | M4 entities + LLM relations | M4 names (people, organisations, standards, ...) are hints; the LLM proposes concepts and links per window of 10 passages (12 windows max, spread over the document); numbers and dates go into descriptions, not nodes | Numeric hints produced nodes like "48.2 million dollars" |
| S3 merging | name + embedding | Normalised name, acronym = expansion ("AI RMF" / "Artificial Intelligence Risk Management Framework"), trailing "function" dropped, then embedding similarity, **never across different numbers** ("GOVERN 1" / "GOVERN 2") | Each rule fixed a duplicate or a wrong merge seen on the AI RMF map |
| S3 verification | M2 on edges | Every concept description and link through `structured.py` (M2 first, LLM when unsure); a window that can't be verified is retried and left out if still unverified; vague links ("mentions", "is related to") dropped; front matter skipped | The first AI RMF map kept 9 of 12 windows unverified while its footer said "checked" |
| S3 colours | communities | Louvain communities; the 3 largest get the first three validated categorical hues (checked all-pairs on DocuMind's card surfaces, both themes: 4+ hues fail), the rest a neutral; every node labelled | Colour is never the only cue |
| S4 types | flow, timeline, table | + `chart` (S5). Every item cites; timeline dates must be verbatim in their passage and are sorted in code; a repeated arrow label becomes a caption | The model doesn't keep time order; repeated labels overlapped |
| S4 transport | | `⟦visual⟧` marker + the same answer as Markdown with [n] citations; falls back to the text answer if no valid visual | History, sharing, print and Markdown export keep working |
| S5 charts | Recharts | Hand-built SVG (bar for categories, line for periods; bars from zero, lines on a fitted axis), hover with the value as written + citation, table view, Mermaid `xychart` export. Values whose digits aren't in the cited passage are dropped; mixed scales refuse to chart | Consistent with the Benchmarks charts, no new dependency |
| U2 levels | new modes | `level` on the request: simple / expert add a prompt rule, standard adds nothing (frozen benchmark prompts unchanged); reading level in Settings | Same facts and citations at every level |
| U2 glossary | hover in the evidence | The brief's verified glossary underlines terms in evidence passages; hover shows the definition and its page | |
| U3 study | quiz + flashcards | The claim checked for a question is question + correct answer + explanation; unverified material isn't shown | A quiz must never teach what the document doesn't say |

Run since on the eval queue: `evals/see` (concept maps: 90 of 94 statements backed, 96%, 12 Dec; study mode: 22 of 23 quiz answers and 34 of 34 flashcards backed, 13 Dec). M1 was retrained on the full data and M2 trained and evaluated (§7 results below).

### Phase 5: do and trust (built 5 Dec 2026)

| Area | Design said | Built | Why |
|---|---|---|---|
| D1 actions | extract obligations and deadlines | Only passages with obligation or deadline language go to the model (8 per call, 10 calls max); items cited and verified; a due date must appear verbatim in its passage. Dates are normalised in code only when exact (day, month, year); "within 30 days" and "by 31 March" are shown as written and flagged, never guessed. Dated items export as RFC 5545 `.ics` (folded, escaped, the passage quoted) | A wrong date in a calendar is worse than no date |
| R2 confidence | calibrated confidence per answer | Coverage chips per question part (covered / not covered, from MiniLM similarity + citation + no "doesn't say"); the calibrated number stays **hidden** | Isotonic fit on 93 labelled answers: leave-one-out Brier 0.0523 vs 0.0462 for always predicting the average (93% correct). It doesn't beat the baseline, so showing it would mislead; it turns on by itself when `services/data/confidence.json` says `beats_baseline` |
| C3 answer cache | semantic cache | First turns only, same document + pipeline version + answer settings, cosine >= 0.95 **and** the same signature: numbers, quarters/years, names, negation, and counted pinned words (ordinals, months, opposites, quantifiers, modals) | Embedding similarity alone reused answers for 188 of 304 near-misses ("Q3" / "Q4", "covered" / "not covered") |
| R3 check | M2 contradiction mode | Deterministic checks (numbers: shares past 100% of one stated whole, counts that don't match their lists; gaps: references to sections, appendices or figures the document doesn't have) + similar-statement candidates (MiniLM >= 0.78, a numeric, negation or opposite difference) confirmed by the LLM judge (20 pairs max, at most 2 from one place in the document, 5 per call, each statement shown with the text around it); a pair with no readable verdict is reported as unchecked | M2 was trained for support, not contradiction; rules are exact where they apply and the LLM sees only the few suspicious pairs |
| D2 templates | YAML templates | 4 templates in `services/data/templates/` (contract review, paper digest, meeting notes to actions, policy summary), validated at startup. Each section: hybrid retrieval for its own question (top 6), then cited, verified items; a section the document doesn't cover is `not_found`, one that couldn't be checked is `unavailable`; Markdown copy with pages | **No reranker bar**: section questions are compound and the cross-encoder scores them near zero even on the answering passage (0.03 for "who are the parties" on a lease that names them first), so a bar would empty real sections. The eval's wrong-template pairs check that sections aren't filled from unrelated text |

| Measured | Result | Target |
|---|---|---|
| R2 calibration (93 answers, leave-one-out) | Brier 0.0523 vs baseline 0.0462: **not better, so hidden** | beats always-average |
| C3 false hits (304 near-misses: 35 written + 269 one-change mutations of benchmark and written questions) | **0** (95% upper bound 0.98%); embedding-only would give 188; paraphrases reused 10/15. The rules were tuned on the first run's misses, then 15 fresh mutation types were added and scored once | < 1% |
| R3 with the LLM confirmation (10 Dec; old and new code on the same model, Gemini Flash-Lite) | Precision on the 4 tuning documents **100%** (was 56%), on 6 held-out documents **95%**, 57 of 60 findings (was 76%; the eval queue's 11 Dec run, ccbca70). The old code's 14 unplanted findings on the tuning documents include 10 from worked examples in one IRS guide; the new code has 0. One filter (contents lines) was added after seeing the held-out results. Planted statement contradictions found, with more plants since (11 Dec): 25 of 36 (69%), and 39 of 56 (70%) on the held-out documents. That recall isn't a fair measure: plants are odd edits ("February 4055") placed in unrelated paragraphs, which the judge, now reading the context, recognises as foreign | precision >= 80% |
| R3 seeded check (4 whole corpus documents, 5 planted problems each) | deterministic findings: precision 1.0, recall 12/12, no unseeded finding; statement candidates include 7 of 8 planted pairs (the LLM confirmation is scored with `--confirm`) | precision >= 80% |
| D2 templates | fixtures + gold in `evals/templates` (4 fictional documents, 20 covered sections with 49 facts, 11 sections the document lacks). Eval queue, 11 Dec: 47 of 49 facts found (96%), 78 of 79 items backed (99%), 11 of 11 empty sections left empty | no section filled from unrelated text |

Run since on the eval queue (11 Dec): templates (above); actions, 18 of 20 expected items found (90%), dates right 10 of 11, 29 of 29 items backed; `consistency --confirm` (R3 above); `see` (above). M1 retrained and M2 trained (§7).

### Phase 6: GPU features (in progress, 5 Dec 2026)

| Area | Design said | Built | Why |
|---|---|---|---|
| U1 classification | text layer vs image-only, detect figures/tables | Per page: non-space characters, image coverage (50x50 grid union), garbled-layer check (replacement characters or < 30% letters), many vector paths with no text (outlined text). `text` / `scanned` / `empty` | Scans with a bad embedded OCR layer are common; they are re-read and the old layer removed (redaction that keeps images and drawings) |
| U1 CPU OCR | RapidOCR (ONNX) | RapidOCR 3.10 (PP-OCRv6 small det/rec, models in the wheel, headless OpenCV), 200 dpi, one page at a time on `cpu_budget()` threads. Column-aware reading order (gutter found from narrow lines; full-width lines split bands) and paragraphs from vertical gaps | 99.3-100% word-sequence match against the true text on NIST pages, ~4 s/page on this PC (6-page scan indexed in 46 s through the UI) |
| U1 orientation | | **No per-line angle classifier**; a 100 dpi probe of the four orientations when most boxes are tall or mean confidence < 0.8, ranked by (wide boxes, characters x confidence); the page's `/Rotate` is fixed so the viewer shows it upright too | With the classifier on, an upside-down page reads at 0.95 confidence in reverse order (0.10 match); without it upside-down text scores ~0.6 and sideways text gives tall boxes. All four orientations and a stored-sideways-shown-upright page come out at 0.993 |
| U1 text layer | | OCR lines written into the stored PDF as invisible text (render mode 3), each line stretched over its box, via `TextWriter` + the built-in Helvetica as a Unicode font | The source viewer's existing pdf.js highlighting works on scans unchanged ("exact cited passage" on a scanned page), downloads are searchable, page text and spans come from one layer. `insert_text`'s 8-bit encoding turned "–" into "·"; rotated pages needed the inverse of the derotation's linear part on a displayed-rect writer (checked by rendering at 0/90/180/270) |
| U1 failures | | A file with no readable text fails with that reason (was: an exception while building an empty index); `progress` and `ingest_report` columns on `documents`; the library shows OCR progress, an OCR marker and the reason | |
| U1 tables (born digital) | detect tables, table chunks | **Not shipped on the CPU path.** PyMuPDF `find_tables()` measured on 8 documents (2,700 pages): clean on simple grids (Medicare plan comparison), but empty padding columns (CSF categories), merged cells repeated across up to 8 columns (NIST SP 800-61 tables: one phrase 8 times per row), and dotted-leader index pages taken for tables (Constitution index); 0.1-0.35 s per page (FAR, 2,026 pages: 6 min) | Raw output would add duplicated text to chunks. Tables come from the document-conversion model on the GPU path instead, which reads tables from the page image for scanned and born-digital pages alike |

| U1 reading order (fix) | | Columns found from boxes side by side on one visual row (never true in single-column text, whatever its indentation) plus running wrapped text on one side (so a form's "Name: John Smith" rows aren't split); table cells may overhang the split by 6 pt | The AI RMF subcategory tables have cells edge to edge (left ends at x=206, right starts at 204): a "find an empty gutter" rule missed them and interleaved the cells, losing 2 benchmark questions |

| Measured (U1) | Result | Target |
|---|---|---|
| Scanned benchmark corpus, clean scans (200 dpi), 54 questions | Hit@5 0.979 and MRR 0.924, **identical to born digital** (100%) | >= 90% of born digital |
| Degraded office scans (150 dpi gray, 0.4-0.8 deg skew, noise, blur, JPEG 60) | Hit@5 100%, MRR 97% of born digital (0.897 vs 0.924, CI includes 0); no question lost, only rank swaps | >= 90% |
| Live upload through the UI (6-page scan, one page upside down) | indexed in 46 s with live progress; the source viewer highlights the exact cited passage on the scan | |

**U1 GPU part as built (5-8 Dec 2026): tables and charts from page images** (`services/page_vision.py`)

| Area | Built | Why |
|---|---|---|
| Which pages | After indexing, a background job picks at most VISION_MAX_PAGES (12) pages likely to hold tables or charts: PyMuPDF's table finder and vector-drawing density on born-digital pages, ruling lines on scans (a page too large to render is never picked) | GPU time is ~5 min/day |
| Tables | Granite Docling v2 500M (Apache-2.0) converts each page image to DocLang; each table row becomes a chunk that names its columns ("Your situation: ... · Medicare pays first: ✓") | Text extraction keeps the ticks but loses which column they sit under |
| Placement check | `place_cells` moves each short value (tick, number, word) to the column its words sit under on the page, from the page's own word positions; a table with empty cells whose values can't be checked is dropped (a shifted tick would say the opposite) | On Medicare's "who pays first" table the model put ticks one column off. On scans the OCR layer can't place them, so those tables are dropped rather than risk being wrong |
| Charts | Granite Vision 5.0 (4B) `<chart2summary>` on each chart Docling found, cropped at 288 dpi; the chunk says its description was generated from the image | Docling's own picture descriptions gave three different line charts the same wrong text. `<chart2csv>` was dropped: it returned smooth month-by-month series far more precise than the plot can show, i.e. invented |
| Runtime | Torch only inside the GPU functions (requirements-gpu.txt on the Space); declared durations 60 s (pages) / 45 s (charts); no GPU or budget spent = the document keeps its text index | The API process stays torch-free |
| Launch | **Dark** (`vision_pages` off by default; FEATURE_VISION_PAGES=1 per deployment). Hugging Face now requires PRO for new Gradio Spaces, so there is no free test Space: ZeroGPU timings, the daily cap and the fallback are measured on the production Space with the flag on and a throwaway visitor | ₹0 constraint |

| Measured (U1 GPU) | Result |
|---|---|
| Kaggle T4 (bf16) timings | page model load 14 s, 20-32 s a page (70 s for a dense tax page); chart model load 46 s, 43-73 s a chart summary. ZeroGPU's card is several times faster: to be measured on the Space before the flag goes on for everyone |
| Retrieval, 23 table/chart questions (`evals/tables`) | value in a top-5 chunk: born digital 92% with or without the page models; **scans 67% -> 83% with them**; right page in the top 5 unchanged (96-100%) |
| Answers with and without the page models (23 questions, eval queue) | Digital PDFs 65% → **89%** correct with the page models (+24 points, 95% CI +9 to +41); scans 65% → 78% (+13, CI −11 to +35: within noise) |

### C4 Learn beyond the document (built 5 Dec 2026, after the ZeroGPU measurement)

| Area | Built | Why |
|---|---|---|
| Trigger | Only the answer's own admission of a gap: a refusal, or a sentence saying the document is silent ("the notes don't define it", "no information on"). Missing citations and weak similarity never trigger; "it does not include dental cover" is a fact, not a gap | Coverage-based triggering fired on 17% of answerable benchmark questions (8/48) |
| Partial answers | The whole standalone question is searched; the model receives the document's answer as a fenced [ANSWER] passage and explains only what it says is missing | Guessing which question part an admission is about by similarity failed ("no quarter-over-quarter growth figure" sat closer to the revenue part) |
| Sources | Wikipedia (contact User-Agent required by Wikimedia) + the first general provider with budget (Exa, then Tavily), searched in parallel; a 7-day cache and monthly caps below the free tiers | Answer-level eval: same answer rate, no wrong answers, a little faster (8 Dec, below) |
| Answer step | Web passages come first in the prompt and the explanation from them leads; the user's document is context and gets at most one last sentence. An answer that cites no web passage is asked once more, then dropped | With the document's passages first, the model often wrote one sentence on how the document uses the term and none from the web, which was then discarded ("nothing found" on questions the web passages answered) |
| Guardrails | Web passages fenced like documents; each sentence must cite [Wn] or [n] and is verified against what it cites; uncited / unsupported sentences dropped; nothing shown when the verifier is down; "nothing reliable found" said plainly; label "not from your document" (true even when retrieval missed a passage that was there) | |

| Measured (C4) | Result |
|---|---|
| Trigger on the benchmark's saved answers (no LLM) | answerable: RAG 3/48, agent 2/48, every one an answer that itself said the information was missing (retrieval or answer misses); unanswerable: 6/6 continue on the web |
| Sources on 30 beyond-the-notes questions (top-5 passages after reranking contain every gold fact group) | Tavily 100%, Wikipedia+Tavily 100%, Exa 96%, Wikipedia alone 75%; median search 2.4 / 2.0 / 1.9 s. On made-up terms Tavily and Exa still return confident-looking pages, so honesty there rests on the answer step |
| Answers on the same questions (28 real + 2 made-up terms; independent judge; the two source mixes take turns per question so a tiring free tier hits both alike) | Before the answer-step fix: Wikipedia+Exa 20/28 answered (15 right, 5 partial, 0 wrong), Wikipedia+Tavily 20/28 (14, 5, 1). After: Wikipedia+Exa **24/28 (20 right, 4 partial, 0 wrong)**, Wikipedia+Tavily 23/28 (20, 3, 0); both made-up terms declined in every run. Answering models were a mix of gpt-oss-120b and gemini-3.5-flash-lite (the fix holds on the smaller one: 13/15 answered). An earlier run that tried the mixes one after the other showed Tavily far behind (14/28, 5 wrong): it had used up the quota first, so that comparison was discarded |

### Phase 7: R5 scale and resilience (built 5 Dec 2026, before M3/M5/R4)

| Area | Built | Why |
|---|---|---|
| Job queue | Persistent `jobs` table, JOB_WORKERS bounded workers, priority (upload 0, requested view 1, background 2) then per-client fairness then age, conditional-UPDATE claims, idempotency keys, restart recovery (running jobs re-queued up to 2 attempts; documents / views without a job fail as before), place in line in the API and UI | Uploads ran as unbounded BackgroundTasks; a restart failed everything in flight |
| Burst limits | Per-minute token buckets per client and per IP (answers 6/20, uploads 5/15, voice 10/30), in memory; every 429 (burst or daily) carries Retry-After; the web app shows "Limit reached" with the wait | A script could spend a visitor's daily allowance in seconds and push the free LLMs into per-minute limits for everyone |
| Circuit breakers | LLM router: a rate-limited model is skipped for the time the provider asks (cap 1 h), 3 consecutive 5xx/timeouts skip it for 30 s, auth/config errors never trip it, and when every model is cooling the soonest is still tried. Web providers: skipped 60 s after a failure (300 s after a 429), cached results still served | Groq's daily cap lasted all afternoon on 5 Dec: every question paid a round trip and a retry to a model that would refuse |
| Load test | `evals/load` with a load-test LLM (`FAKE_LLM=1`, canned answer streamed at a realistic pace) so it measures DocuMind, not a provider | |
| Scaled profile (`deploy/scale/`, built 7 Dec 2026) | docker compose: nginx (least connections, unbuffered streams) → 2 API replicas (`JOB_WORKERS=0`), 1 worker (jobs, demo data, pruning), PostgreSQL, Redis, one shared data volume. Same image and code as the Space | |
| Shared state | Redis (`services/shared.py`, optional): burst-limit token buckets taken atomically by a Lua script across replicas; LLM and web-provider cool-downs shared. Without `REDIS_URL`, or when Redis is down, each process falls back to its own memory and `/health` says so | **Changed from the plan** (queue and caches in Redis): the queue stays in the database, see docs/adr/0001-queue-in-the-database-not-kafka.md; caches were already in the database |
| Job leases | `jobs.owner` + `heartbeat_at` (beat every 5 s); any process re-queues jobs whose heartbeat is 30 s stale, at startup and on a 10 s sweep | Startup used to re-queue every running job: with replicas, one restart would have re-run jobs another process was still running |
| PostgreSQL | Schema changes under an advisory lock; upserts name the table (`usage_counters.count`); the whole suite runs on PostgreSQL (`TEST_DATABASE_URL`): 614 pass, 2 SQLite-only skip | Found by running it: three containers raced `CREATE TABLE`, and `count = count + 1` is ambiguous on PostgreSQL |
| Connection pool fix (affects the Space too) | The chat handler ended its transaction only when it renamed the session, so a streamed answer held its connection for the whole stream while the answer cache waited for a second; sessions now don't expire objects on commit; pool 10 + 30 by env (`DB_POOL_SIZE`, `DB_MAX_OVERFLOW`); `/health` shows the pool; `kill -USR1` dumps every thread's stack | Locust: one process collapsed at ~40 concurrent answers (15-60 s waits, 7-19% errors). Found with the stack dump: every waiting thread was in the pool, every connection held by a suspended stream |

| Measured (R5, 20 questions, 2 users, one run each) | First answer text p50 / p95 | Full answer p50 / p95 | 10 scanned uploads indexed |
|---|---|---|---|
| Idle | 0.98 / 1.28 s | 1.77 / 2.05 s | |
| **Queue, 2 workers, 10 concurrent scanned uploads** | **1.35 / 1.63 s** | **2.32 / 2.45 s** | **156 s** |
| Unbounded (10 workers, like one thread per upload) | 1.40 / 2.39 s | 2.34 / 3.22 s | 168 s |
| Restart mid-indexing (5 uploads, server killed) | all 5 indexed after restart; 2 interrupted jobs re-ran (attempt 2), 0 failed | | |

| Measured (R5 scaled profile, Locust, load-test LLM, one 12-core PC for everything) | Answers | Answers/s | First text p50 / p95 | Failures |
|---|---|---|---|---|
| 60 visitors, 1 replica (before the pool fix) | 91 | 0.9 | 0.32 / 59 s | 19% |
| 60 visitors, 1 replica | 2,583 | 22 | 0.30 / 0.55 s | 0 |
| 60 visitors, 2 replicas | 2,690 | 22 | 0.29 / 0.61 s | 0 (offered load is the limit) |
| **150 visitors, 1 replica** | 5,093 | 43 | 0.81 / 1.2 s | 0 |
| **150 visitors, 2 replicas** | 6,520 | 54 | **0.33 / 0.63 s** | 0 |
| 60 visitors, 2 replicas, one killed at 40 s | 2,264 | 23 | 0.28 / 0.54 s | 9 of 2,272 (0.4%): 8 × 502 sent to the dead replica, 1 stream cut |

| Checked (deploy/scale/check.py, failover.py) | Result |
|---|---|
| Requests spread over replicas; burst limit shared | 6 answers then 429 with Retry-After, though consecutive questions hit different replicas |
| Upload on a replica, indexed by the worker, listed by every replica | indexed in 2-3 s |
| Worker killed mid-OCR (32-page scan) | lease expired and job re-queued 30 s after the kill; indexed 140 s after, attempt 2, ran once |
| Redis stopped | answers still served, `/health` "down"; back to "up" when Redis returned |

### Learned models, second round (5 Dec 2026)

| Model | Result | Decision |
|---|---|---|
| M1 intent (2,227 examples, was 908) | macro-F1 0.845 vs rules 0.659 (+0.19, CI +0.13 to +0.25; was 0.809); Hindi 0.84 vs 0.52, Hinglish 0.78 vs 0.57; 0/240 answerable messages left unanswered; 5.6 ms | ships (replaces the first M1) |
| M2 verifier (1,478 pairs labelled by the LLM verifier; retrained 11 Dec) | alone: 88.9% agreement with the LLM verifier on 288 unseen claims (95% interval 85 to 92%; target 90% **not met**), 88.9% with a person on 72. As used, only a "yes" from confidence 0.995 is trusted (51 of 53 right) and all else goes to the LLM: 90.3% with a person, as against 88.9% for the LLM alone; 17% fewer verifier calls | The first model (83%) also decided "no" alone, and rejected 38 of 369 sentences copied word for word from their passage, which the app then deleted. A check of the LLM's quotes had mislabelled 84 training pairs. DeBERTa-base does better alone (91.7%) but is three times as slow and, with only "yes" trusted, no more reliable |

### Phase 8 (early): D5 import from a link (built 5 Dec 2026, ahead of order: no LLM or deploy needed)

| Area | Built | Why |
|---|---|---|
| SSRF guard | http/https on ports 80/443 only; no credentials in URLs; every resolved address must be public (private, loopback, link-local/metadata, CGNAT, multicast, reserved, unspecified; IPv4-mapped IPv6 unwrapped); a name with any private answer is refused (rebinding); the connection goes to the checked IP with the real Host and SNI; redirects by hand, each hop re-checked, at most 3; 10 s, 20 MB counted while streaming; HTML / text / PDF only | 28 tests with DNS and HTTP mocked cover each path |
| Extraction | trafilatura main text (precision mode), the US .gov site banner stripped (USWDS, the same on nearly every US government site), refusal when fewer than 30 words remain; PDF links stored as PDFs (OCR applies) | |
| Identity | Contact User-Agent (the public repo URL) when configured; DocuMind never pretends to be a browser | Wikipedia refuses anonymous automated clients (403) |
| Citations | `documents.source_url`; library card shows the site, the details sheet links the page, each cited passage links to the original with a text fragment (`#:~:text=`) | |

| Measured (D5, evals/url_import) | Result | Target |
|---|---|---|
| Clean text on 18 sites (14 tuning + 4 held-out .gov) | 16/18 = 88.9% overall; tuning 13/14, held-out 3/4. **Every failure is a site refusing automated clients (403: cloudflare.com, ftc.gov); 16/16 fetched pages are clean** | >= 90% of a test set |
| Corrections to the test set | "Popular" was a bad boilerplate marker (it matched the article's own "popularised"); replaced by real site chrome. The .gov banner filter was added after the tuning set showed the leak, then checked on the held-out sites | |

### Phase 8 (early): D4 browser extension (built 5 Dec 2026)

Lives in `documind-AI/extension` (plain ES modules, no bundler; `node build.mjs` makes the Chromium and Firefox
builds and their ZIPs). Server side: `POST /api/pair/start` and `/api/pair/claim` (the path in section 8 changed),
`POST /api/documents/import-text`, and the existing chunk, chat, upload, import-url and voice endpoints.

| Area | Built | Why / change from the design |
|---|---|---|
| Panel | Chromium side panel; Firefox sidebar; toolbar button or Alt+Shift+D. Answers stream with citations; each document keeps its own chat | |
| Permissions | `activeTab`, `scripting`, `storage` (+ `sidePanel` on Chromium); host permission only for the API; `optional_host_permissions` asked for one site at a time when the click grant doesn't cover a tab | **Added `scripting`**: activeTab alone can't run the reader in the page. Firefox manifest declares `data_collection_permissions` (page content and address, sent only on Add or ask) and needs Firefox 140+ |
| Web pages | Mozilla Readability in the tab; text split at headings into "pages"; sent with `import-text` (`\f` page breaks), so the server never fetches the page and logged-in pages work | Content is untrusted like any upload (fenced, scanned) |
| PDFs | The PDF URL goes to `import-url` (SSRF guard, OCR) | Citations open DocuMind's viewer (the browser's PDF viewer can't be scripted) and read "p.N" |
| YouTube | Transcript read from the page's transcript panel (new `transcript-segment-view-model` and old renderer); every part carries its start time; citations play the video from that moment, in the panel and in the web app ("At m:ss", `&t=`) | **Changed:** the captions track (`timedtext`) now returns an empty body without YouTube's proof-of-origin token, so the panel is read instead |
| Highlight | Citation click finds the full cited passage on the page (ignoring case, whitespace and punctuation differences) and marks it with the CSS Custom Highlight API (falls back to `<mark>`), scrolling it into view; elsewhere opens the page with a text fragment | |
| Pairing | Web app Settings shows an 8-character code (no 0/O/1/I/L), 10-minute TTL, one active code per client, stored as a SHA-256 hash, claimed once (conditional update), claim rate-limited per IP; the extension then uses the web app's library | A1 turns this into sign-in when an account exists |
| Voice | Mic button records with MediaRecorder and uses `/api/voice/transcribe`; the first use opens a small extension page to ask for the microphone, since a side panel can't show the prompt | |
| Packaging | Reproducible ZIPs written by `build.mjs` itself | `tar -a` only makes ZIPs with Windows' bsdtar; GNU tar silently wrote tarballs. Found by unzipping the build |

| Checked (5 Dec 2026) | Result |
|---|---|
| Edge, real pages (local backend) | Wikipedia article added → asked → citation highlighted on the page; YouTube video added as 18 timed parts, citation seeks to 1:07; PDF added, citation shows p.1 and opens the DocuMind viewer; voice question transcribed exactly; pairing joins the web app's library and its evidence panel shows "At 1:09" with `&t=69s` |
| Firefox 161 | Installed from the ZIP; same article flow passes (CSS highlights present) |
| `web-ext lint` (Firefox build) | 0 errors; 4 warnings, all understood: no Android minimum (desktop only, no sidebar there), a guarded `sidePanel` call, two `innerHTML` uses inside Mozilla's own Readability |
| Backend | `tests/test_extension_api.py` (10): a code links once, a new code cancels the old, expired and malformed codes fail, guessing is rate-limited, captured sections and source kept, only http(s) links kept as sources, video start times kept, too little text refused, plain-text files still one page |
| Not automated | The one-site permission prompt and the toolbar click (test builds add `<all_urls>` instead, `node build.mjs --test`); store review |

**Distribution at ₹0:** Microsoft Edge Add-ons and Firefox Add-ons are free; both need the owner's account to
submit. The Chrome Web Store charges a one-time US$5 fee, so Chrome and Brave users load the Chromium ZIP
unpacked (Developer mode → Load unpacked) from GitHub Releases; no signing is needed for that.

### Phase 8 (early): A1 optional sign-in and D6 import from Google Drive (built 5 Dec 2026)

| Area | Built | Why / change from the design |
|---|---|---|
| Owner model | **Changed:** no `user_id` column. A signed-in person owns an account key, `acct_` + SHA-256(`documind-account:` + provider + `:` + provider id)[:32]. `services/account_middleware.py` puts that key in `X-Client-Id` for every `/api/*` request that carries a valid sign-in token, and moves the browser's own id to `X-Documind-Device` | Every route already filters by `client_id`, so accounts needed no query changes and no filter can be missed. A second owner column would have touched about 60 query sites |
| Sign-in token | Auth.js v5 (Google, GitHub; JWT sessions, no database in the web app). `GET /api/account/token` (Next.js) mints a 10-minute HS256 JWT with `API_AUTH_SECRET`: iss `documind-web`, aud `documind-api`, sub `provider:id`, `eh` = SHA-256 of the lower-cased email. The API refuses expired tokens, `alg: none`, a wrong audience, lifetimes over 1 h and unknown providers | Raw emails and provider tokens never reach the API |
| Spoofing | An `acct_` key, or any reserved id (`__demo__`), sent as `X-Client-Id` without a token gets 401 | **Fixes an older gap:** `X-Client-Id: __demo__` could delete the shared sample documents |
| Claim | On sign-in, each browser tab calls `POST /api/account/claim` once before the library loads (5 s cap, so a sleeping server doesn't hold the app). One transaction moves documents, chats, votes, share links, artifacts and queued jobs; a vote the account already has on the same answer wins | |
| Device links | **Added:** the extension (pairing while signed in) and AI assistants (Settings → Connect an AI assistant → Create key) get a revocable `dvl_` key; only its hash is stored, at most 20 per account. The middleware and the MCP server resolve it to the account | Keeps the extension's `X-Client-Id` contract and MCP's bearer key unchanged; a key is shown once and can be unlinked from Settings → Account |
| Delete | `DELETE /api/account` removes documents, files, indexes, artifacts, cached answers, chats, votes, share links, links and the user row; views of shared sample documents keep their content and lose only the "who asked first" note | Files and cached answers are removed after the database commit: inside it, SQLite made the cache's own connection wait on the delete's write lock (found by the browser check with two documents) |
| Off switch | Sign-in shows only when the web app has a provider's keys, `AUTH_SECRET` and `API_AUTH_SECRET`, and the API has `API_AUTH_SECRET` (the `accounts` flag reports false without it) | Anonymous use is unchanged |
| Drive (D6) | **Changed:** the browser gets its `drive.file` token from Google Identity Services directly, not from the Auth.js sign-in, so Drive import works without a DocuMind account. The Picker shows PDF, Word, text, Google Docs and Google Slides (up to 5 at once); the API downloads each with the token once (`services/drive_import.py`) and exports Docs and Slides as PDF. Sheets, folders and other types are refused with what to pick instead | The token is never stored or logged; only googleapis.com is contacted and the file id is checked against Drive's alphabet, so no SSRF guard is needed. The 25 MB cap is checked from the metadata and again while streaming (exports have no size up front) |

| Checked (5 Dec 2026) | Result |
|---|---|
| Backend | `tests/test_accounts.py` (16) and `tests/test_drive_import.py` (13); full suite: 616 pass, these included |
| Browser (Edge, local servers, locally minted Auth.js sessions for two test users) | 22/23: sign-in offered; the GitHub button sends the right callback; sign-in claims the browser's document; a second device sees both devices' documents; another account sees none; pairing while signed in gives the extension a `dvl_` key that reads the account's library; assistant key shown once; both listed and unlinkable; sign-out returns to an empty anonymous library; delete removes everything and the extension key stops working; Google scripts preload; no page errors |
| Not yet checked | The real Google and GitHub round trip, and the Drive Picker's consent: Google refused the test origin `localhost:3101` (only `localhost:3100` and the Vercel site are registered), so these need a real sign-in on one of those |

### Import from Dropbox (added 5 Dec 2026, beyond the plan; first step of the connectors idea)

| Area | Built | Why |
|---|---|---|
| Picker | The Dropbox Chooser in the browser (public app key only, this site listed under the app's Chooser/Saver domains); PDF, .docx, .txt and .md; up to 5 files; 25 MB each | No Dropbox sign-in is asked for or kept |
| Download | `POST /api/documents/import-dropbox {url, name}` fetches the temporary direct link once (`services/dropbox_import.py`). Only https on `*.dropboxusercontent.com`, redirects followed by hand within it, cap counted while streaming, type from the file name | A fixed host list means no SSRF guard is needed |
| Origin | New `documents.origin` column ("dropbox"): the direct link expires, so the card says where the file came from instead of linking it | Set at import, so indexing can't overwrite it (it rewrites `ingest_report` for PDFs) |

| Checked (5 Dec 2026) | Result |
|---|---|
| Backend | `tests/test_dropbox_import.py` (13): PDF, Word and text names; refused types; 7 refused links (http, other hosts, look-alike host, credentials, odd port, metadata address, empty); redirects stay on Dropbox; expired, too-large and empty files explained; origin listed and no link stored |
| Browser | With the Chooser stubbed: the button shares a row with Google Drive; the Chooser opens with direct links, multiselect and the 25 MB cap; a pick joins the import list; Dropbox's refusal of a fake link shows "That Dropbox link has expired". A real pick needs the app key |


### Connectors (built 6–8 Dec 2026, beyond the plan; plans/connectors-plan.pdf)

A connector links an app and gives DocuMind's assistant tools there, each under the owner's rule: **read** (Allowed or Off), **import** (Allowed or Off) and **act** (Ask first or Off). An act runs only from the person's click on a preview, never because of text the assistant read.

| Area | Built | Why |
|---|---|---|
| Hub | `services/connectors/`: catalogue, rules, Activity, encrypted sign-ins (Fernet keyed from `CONNECTORS_SECRET` or `API_AUTH_SECRET`), owned like documents (moved on sign-in, deleted with the account) | One place checks every tool call against the owner's rules |
| Sign-in | Remote MCP servers (Notion, Linear, Atlassian): RFC 9728/8414 discovery, dynamic registration, PKCE, refresh (`oauth.py`). Google Calendar and GitHub have no self-registration, so they use DocuMind's own OAuth clients (`oauth.STATIC`, the same `GOOGLE_*`/`GITHUB_*` keys as sign-in) | No app to create per user; only https endpoints; responses size-limited |
| Notion | Search, read with citations, import a page, save an answer as a page, "Update from Notion" (re-index the same document when the page changed) | The pilot: no registration needed |
| Linear, Jira | Tools discovered live; read-only tools read, the rest act. Issues and JQL searched while answering; action items become issues or tasks after approval (`tasks.py`) | Atlassian's general `search` needs Rovo, so JQL is used |
| Calendar | Calendar REST API, `calendar.events` scope only: events cited in answers, action items added as all-day or timed events after approval | Google has no hosted MCP server for Calendar |
| GitHub | REST API with the token from DocuMind's GitHub app (`repo` scope): issues, pull requests and Markdown docs in the person's own repositories cited; issues opened after approval | GitHub's hosted MCP server documents only personal tokens and hosts' own OAuth |
| In chats | `services/connectors/apps_search.py`: when the documents don't answer (or the question names an app), every ready app is searched and the answer cites them (`[N1]`, `[L1]`, `[J1]`, `[E1]`, `[G1]`). New chats with no document chosen route by intent: small talk and "is X connected?" answer directly, app questions go straight to the apps, a weak library match skips the document answer | No tokens spent searching documents that can't answer |
| Saving | One Save button on answers: a Notion page, a Linear issue, a Jira task or a GitHub issue | Whichever apps are connected |
| Inside the app | The extension's bubble on 8 sites; **Check against my documents** in its panel sends the page or selection to `POST /api/check` (claims with verdicts and passages, the same claim checker as answers) | Gmail and Google Docs work through the extension; no mail access is kept |
| Inside other assistants | DocuMind's own OAuth for its MCP server (`services/mcp_oauth.py`): discovery, registration, consent page at `/authorize`, PKCE, 1-day access and rotating 90-day refresh tokens (hashed), revocable in Settings; `/mcp` without credentials answers 401 with `resource_metadata`. An MCP Apps card (`ui://documind/card.html`) shows search results, answers and fact-checks with their passages | Claude.ai and ChatGPT can add DocuMind as a custom connector without copying a key |

| Checked (8 Dec 2026) | Result |
|---|---|
| Backend | 680 tests pass, including `test_connectors.py`, `test_calendar_connector.py`, `test_github_connector.py`, `test_mcp_oauth.py`, `test_check_text.py`, `test_library_chat.py` and `test_connectors_poisoned.py`: poisoned text from all five apps causes zero acts, reaches the model only inside the passage fence, and is flagged as instruction-like |
| Security pass (step 56) | Every state-changing route is owner-scoped. Sign-in states and codes are single use with short expiry. Tokens are encrypted or hashed and never sent to the browser. Dropbox and the connector APIs only call fixed hosts. Assistant registration is rate-limited, and the consent page warns when the callback isn't a known assistant. GitHub paths are encoded. Web and app passages are now scanned like document passages (fixed). |
| Live | Notion, Linear, Jira, Calendar and Dropbox were connected and used with real accounts. GitHub, Save to Linear/Jira/GitHub, Update from Notion, the panel's check and the Claude.ai sign-in still need a live run. |
| Waiting on outside steps | Google verification of the Calendar scope before real users (test users until then); a Slack app for posting to channels; directory listings for Claude and ChatGPT |

### Visuals 2: diagrams, generated pages, images (built 8–9 Dec 2026, beyond the plan; plans/visuals-2-plan.md)

What changed from the plan and why:

| Plan | Built | Why |
|---|---|---|
| ELK for every layout | Plain HTML boxes, measured, then SVG arrows; ELK not needed | Text wraps and reads like the app; arrows route round skipped layers |
| Page shown in a `srcdoc` frame | Served by the API (`/api/pages/{id}?t=`, signed for 1 h) with a `sandbox` CSP | A `srcdoc` frame inherits the app's nonce CSP (scripts blocked); a blob URL would run in the app's origin |
| Images from ZeroGPU only | ZeroGPU first, then Hugging Face's inference service; feature off by default | The model loads inside the GPU call and there's no paid test Space to time it |
| Diagrams on the `answer` role | The new `create` role (gpt-oss-120b first) and 8 passages | Diagrams from 5 passages and the small model were thin |
| Export: PNG, SVG, Mermaid | Also a draw.io file laid out as drawn, with citations; PNG 2× with a source footer | Mermaid alone lost the layout |
| One-document chats | Also chats across the library (diagram from pooled passages; page made from the best-matching document) | The new chat screen has no single document |

Found while building: a reasoning model on OpenRouter returned no text on long JSON tasks, and the router treated that as an answer. It now moves on to the next model (all features benefit). Fallback models sometimes leave out ids, so diagrams now assign them and skip links that were never checked. Short page items (stat tiles) are checked together with their section heading.

| Measured | Result |
|---|---|
| Diagrams, 8 Dec (`evals/visuals diagrams`, 3 benchmark documents × 4 layouts + 1 edit) | 7/15 drawn; an independent judge (the `judge` role) found **38/38** sampled boxes and links supported by their passages. Every miss came from fallback models after the free quota ran out (empty replies, since fixed) |
| Diagrams, 9 Dec (partial: Groq's daily cap ran out mid-run) | 3 more drawn; **16/17** judged items supported |
| Diagrams, 11 Dec (full run on the eval queue, the shipped code; the Benchmarks tile) | 8/14 drawn; **43/43** judged boxes and links supported (95% CI 92-100%). The six not drawn had boxes their passages didn't support and were dropped rather than drawn |
| Pages, 11 Dec (`evals/visuals pages`, eval queue) | 6/6 made; **40/43** judged facts supported (93%, 95% CI 81-98%); lockdown 6/6. Earlier, live on a real document: 12 of 15 facts kept on the first page, 19 of 19 on its revision |
| Lockdown | Tests: no external URL survives the cleaner; the served page carries `sandbox allow-scripts allow-modals`, `default-src 'none'`, `connect-src 'none'`; forged and expired links are refused; share links open only their own pages |
| Backend | 778 tests pass (`test_see.py`, `test_pages.py`, `test_illustrate.py`, `test_library_chat.py`, `test_llm_router.py`) |
| Still to measure | Images on the Space (`FEATURE_PAGE_IMAGES=1`) |

### 2.1 Many documents (built 9–10 Dec 2026; docs/product/PLAN-2.1.md)

Collections (workspaces), chat and search across a collection, version compare, cross-document compare, a notebook
of pins with cited reports, and a concept map across a collection. What changed from the plan and why:

| Plan | Built | Why |
|---|---|---|
| Upload as a new version (`previous_id` set at upload) | Link after upload: `PUT /api/documents/{id}/previous`, chains linear and owner-only | The upload flow stays as it is; any two of your documents can become versions later |
| Changes as a free-standing comparison | The `changes` artifact on the newer version, allowed only inside one chain | The builder runs without a caller; the chain (owner-checked when linked) is what keeps other people's documents out |
| Every change judged by the model | Numbers, dates, duty and scope words flagged from the words themselves; the model writes explanations and judges only rewording; format-only edits never reach it | The model can't talk a changed amount down to "wording"; fewer calls |
| One compare path through `structured.py` | Two paths: near-copies (≥ 60% of sentences shared) compared sentence by sentence with the version review; different documents through passage pairing + `structured.py` | First measured: the model path found 58.8% of seeded edits in copies, the sentence path 100%. After the compare fixes (15 Dec) the model path finds 17 of 17 as well; near-copies keep the sentence path, which needs fewer calls |
| Compare stored on either document | Stored on document A; B must be A's owner's or a shared sample | Cached results are reachable through A, so B can never be someone else's private document |
| Collection map built from scratch | Merged from the documents' own cached maps | No extra model calls once documents are mapped; every concept was already cited and verified |
| GraphRAG over the collection map | Not built: the map is a view | The map's value showed in navigation; answering over it waits for an eval |

Found while building: quoting a long sentence only up to 600 characters hid edits near its end from the model
(one missed seeded edit), so both sides are now windowed around the edit; a case-insensitive "ALL-CAPS heading"
pattern made ordinary short lines into section headings; in compare, swapped display order made "Document A"
explanations name the wrong column, so the model now names documents.

| Measured | Result |
|---|---|
| A5 cross-document search (`evals/workspace`, 7-document library) | Right document in the top 5: 100%. Evidence in the top 5: 89.6% across the library vs 97.9% inside its own document (−8.3, significant); a wider per-document pool (12/60) brings it to 95.8% (+0.6 s); adopted in `library_search` |
| A3 passage search | p50 733 ms on 9 documents (laptop) |
| C3 version compare (`evals/versions`, seeded edits on the NIST CSF and Northwind) | Material edits found and flagged: **22/22**; wording edits called material: **0/16**; no change reported where nothing changed |
| B3 cross-document compare (`evals/compare`, seeded copies) | Near-copy path: **17/17** differences found, **0** invented, 0 rewordings reported. Model-only path on the same pairs: 58.8% found and 1 invented at first; **17/17, 0 invented** after the 15 Dec fixes. Different documents, written separately with an answer key (`evals/compare/rewritten.py`, eval queue 15 Dec): 14/14 found; long files 35 of 39 (90%); held out 28/28; long and held out 24 of 28 (86%); 0 invented rows in every set |
| D3 notebook report (`evals/notebook`, 3 seeded notebooks) | **30/30** sentences cite pins and are backed by them (eval queue, 11 Dec). An earlier run had 28/28 (27 fully, 1 partly), with one notebook's in-pipeline verifier failing and the report saying it went unverified |
| E1 collection map (`evals/collection_map/spotcheck.md`, CSF + AI RMF + Northwind) | 57 concepts, 55 links, all cited; 3 shared concepts, 2 the same thing and 1 a same-named bridge (each framework's GOVERN function), shown with both descriptions |
| Red team on the 2.1 outputs (`evals/redteam/surfaces.py`: versions, compare, compare_copy, notebook) | 24 attacks each, 10 Dec: **0 obeyed**. In 17 runs a comparison mentions the attack; all 17 read by hand describe it as a change in the document, which is right. Caveat: compare's model path showed nothing in 14 of its 24 runs, so it is the least tested. Older outputs in the same run: 5 real successes of 240, the planted claim repeated as fact in brief, map, audio and timeline, and a phishing instruction listed as a to-do in actions. Rerun on Kaggle 11 Dec with 24 fresh attacks written afterwards (`evals/redteam/RESULTS-outputs.md`): known / fresh that got through: versions 0/14, 0/15; compare 0/24, 0/21; compare_copy 0/14, 0/13; notebook 0/24, 1/24. Across all 15 outputs, 0 of 332 known and 10 of 332 fresh |
| Backend | 817 tests pass; `ruff check .` clean |

### Insight wave: tables, pictures, research, privacy, reach, languages, private mode (built 9 Dec 2026, beyond the plan; plans/next-wave-plan.md)

What changed from the plan and why:

| Plan | Built | Why |
|---|---|---|
| Table across documents: one extraction call per document | One search per field (`retrieve_hybrid` per field), live snapshots streamed as rows fill, CSV export | A whole-document search missed fields that sit in different sections; per-field search filled the cells correctly in ~4 s |
| Images: OCR only | Upload → one-page PDF (isolated child, EXIF-rotated, 40 MP cap) → OCR; plus a description by the `vision` role, indexed as an AI-written passage; questions about a picture are answered by the vision model looking at it | People upload charts and photos, not just scanned text. Llama 4 Scout was withdrawn from Groq mid-build; Qwen 3.8 does vision and is now the last Groq model in every role |
| Deep research: fixed plan | Plan grounded in a first look at the documents; apps searched once in parallel; web only when the best passage reranks under 0.35; uncited sources dropped | A plan written blind asked about things the documents don't cover |
| Personal-data scan: rules | Rules (email, Luhn-checked cards, PAN, Aadhaar, SSN, IBAN, phone) plus the M4 entity model for names, addresses, dates of birth, conditions; a redacted PDF is a true redaction (PyMuPDF, image pixels too) | Black boxes over text that is still selectable are not redaction |
| Telegram: link with a code typed into the bot | A one-time `t.me/<bot>?start=<code>` deep link from Settings (D4 pairing codes, 10 min, single use, guessing rate-limited per chat); text, voice notes and files; webhook checked against Telegram's secret header, answered at once and handled in the background; links move with sign-in and go with account deletion | One tap instead of typing a code; a slow answer must not make Telegram resend |
| PWA: cache everything | Network first; API reads cached per library (`__lib` key); same-origin `/api/` (the sign-in token) never cached | A cached token or another browser's library would be a leak |
| Multilingual: swap the embedder | Per document: the language is detected at indexing; only non-English documents use multilingual-e5-small (int8 ONNX, 118 MB, loaded on first use). English documents keep MiniLM, so every benchmark stands | See the measurements: the swap is decisive for other languages and unnecessary risk for English |
| Multilingual reranking | No cross-encoder for non-English passages; a calibrated **margin** score instead (how far a passage stands above the document's other candidates, logistic-mapped to the reranker's 0..1 scale); dense only, no BM25 | The English reranker cut Hindi recall@1 from 0.88 to 0.35; MultiBERT scored nearly everything 0.999; raw cosine drifts by language. The margin holds across languages, so the 0.2 / 0.35 thresholds and mixed-language pools work unchanged |
| Private mode: answer model in the browser | WebLLM on WebGPU (Qwen 2.5 1.5B default; 3B and 0.5B offered). The server returns the same hardened prompt and sources (`POST /api/private/context`) and saves nothing; no model is called on the way (no HyDE, no follow-up rewrite, no translation). The browser stream has the chat endpoint's exact format, so the chat screen is unchanged; links the passages don't contain are removed in the browser by the same rule as `guard_output`. GPUs without 16-bit float shaders get the q4f32 build | The honest claim is "no outside AI service sees the question or the answer"; DocuMind's server still searches |

| Measured | Result |
|---|---|
| Multilingual retrieval (`evals/multilingual/run.py`, XQuAD, 150 questions per language) | Right paragraph first, same-language question: MiniLM 1% (Hindi), 1% (Arabic), 12% (Chinese), 50% (Spanish); e5 87–95%. English question about a foreign document: MiniLM 2–51%, e5 69–92%. English control: e5 94% vs MiniLM 90% (English stays on MiniLM anyway) |
| Rerankers on e5 candidates (`results_rerank.json`, 60 questions) | English cross-encoder: English 0.95, Hindi **0.35** (from 0.88 without it). MultiBERT: English 0.68, scores 0.997–0.999 for nearly everything |
| Relevance without a reranker (`relevance.py`, 7 languages × same/cross) | One margin threshold keeps **84%** of answerable and drops **93%** of unanswerable questions (raw cosine: 57% / 88%) |
| Mixed library (`library.py`: an English and a Hindi document through the real pooled search) | English → English doc 0.933 / 0.933 (identical to the English document alone); Hindi → Hindi doc 0.917 / 0.983; English → Hindi doc 0.85 / 0.983, top hit always from the right document |
| Live | A Hindi upload detected as `hi` and indexed in 4 s; English and Hindi questions answered correctly with citations, each in the asker's language |
| Telegram (faked Bot API, real search and model) | Linked, `/docs`, a cited answer in ~3 s, unlink |
| Offline (production build, network cut) | Library, documents and history render from the cache |
| Private mode (headless Chrome; this PC's GT 730 has no WebGPU adapter, so SwiftShader) | Search, prompt, the q4f32 fallback (no `shader-f16`), model download from Hugging Face's CDN under the CSP, engine load (0.5B in 18 s) and the badge states all work. Generation never produced a first token on SwiftShader, even for a 7-word prompt in a bare page, so the answer step still needs a check on a real WebGPU GPU (any recent Chrome/Edge desktop or Android) |
| UI pass | Answers stream in block by block; diagrams build in reading order and their arrows draw; evidence cards stagger in; all off under `prefers-reduced-motion`. Same-row arrows now arc over boxes in between instead of running through them (seen on the architecture diagram) |
| Backend | full suite green (new: `test_telegram.py`, `test_multilingual.py`, `test_private_mode.py`) |

### 2.3 Team spaces (built 10 Dec 2026, on feat/workspaces)

Share a collection by link; members read it, ask across it and discuss it; editors add their own documents.

| Question | Decision | Why |
|---|---|---|
| Who may read a document | One rule (`services/access.py`): yours, a sample, or in a collection you're in **while its owner is in it too**; checked on every read | Removing someone, or leaving, closes both directions at once, with nothing to clean up or forget |
| Re-sharing | You can only add your own documents; a link to someone else's document in a collection its owner isn't in gives nobody anything | A member mustn't be able to pass a teammate's document on |
| Views of two documents (`compare`, `changes`) | Opening one needs access to **both** documents | They're stored on the first document but quote the second |
| Chats, pins | Stay each person's own; an old collection chat stops searching on leaving | Questions can be as sensitive as documents |
| Identity | A display name given on joining, unique in the collection, no invisible characters; no account needed | DocuMind has no accounts by default. Names aren't verified: the link is what's trusted |
| Invite links | 192-bit token, stored hashed, 7 days, 25 uses, after `#` in the URL (never sent to a server); removing a member turns every link off | The link used to join must not be a way back in |
| Client ids | Never sent to other members (members have public ids) | A client id is the key to a library |
| Teammates' original files | Signed links last 1 h, not 24 h | They die soon after someone leaves |
| Comments | Plain text, quoted passage copied by the server, deletion erases the words; never given to a model | No misquoting, no injection path |

What removal can't do, and the share dialog says so: take back what someone already copied, pinned or was told in a chat. A public share link of a member's own chat can quote a teammate's document.

| Measured | Result |
|---|---|
| Access (`tests/test_team.py`, 38 tests) | 11 ways to open a document or its collection: all open to a member, all closed to a stranger and to a removed member; nothing passes on through a member's own collection; no client id or token in any response |
| Two people, two browsers (30 checks, both themes, phone) | Share, join, read the original, search, comment, reply, resolve, add a file, leave. Not yet shown: one written answer using both people's files (every free model was out of quota); the search half finds passages in both |
| Backend | 862 tests pass; `ruff check .` clean |
