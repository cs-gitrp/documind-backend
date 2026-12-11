# DocuMind 2.0: Build Plan

**Status:** ready to start, 3 Dec 2026 · **Companion docs:** [PRD](PRD.md) · [TRD](TRD.md)

How to read this: phases ship on their own; each step is roughly one working day and ends in one or more
commits pushed as that day's batch (a steady contribution history, not one big push). Feature IDs refer to
the PRD. Estimates assume one developer with an AI pair; total ≈ 62 working days.

## Definition of done (every step)

- Tests pass (`pytest`, `ruff`, `tsc`, `next build`); the frozen-prompt test still passes.
- If the step changes answers: its eval runs and the results JSON is committed.
- If the step changes the UI: Puppeteer check in dark and light, no page errors.
- Graceful fallback implemented and tested (quota out, model unavailable).
- Conventional commit(s); pushed in the day's batch after a quick live check.

## Branching and release flow

- One short-lived branch per feature from `main` (`feat/feedback`, `feat/voice-mode`, …); daily commits pushed
  to it.
- A PR per complete feature, titled with its ID (e.g. "R1: feedback"), linking the PRD; CI must pass.
- **Merge with a merge commit only (no squash, no rebase)**, so each day's commits keep their original dates on `main`; feature-branch commits count on the contribution graph once merged.
- Unfinished work merges dark behind feature flags; the backend deploys to the Space only after CI passes on
  `main`; Vercel previews each frontend PR.
- Tag `v2.0.0` with release notes when Phase 9 ends. Work already finished before Phase 0 day 3 goes straight
  to `main`.

## Phase 0: Foundations (days 1–5)

| Day | Step | Done when |
|---|---|---|
| 1 | Push batch 1 (backend: README showcase, conversation layer). Check the live Space and Vercel for ad hoc issues. | Space healthy; small talk, follow-ups and reasoning work live |
| 2 | Push batch 2 (frontend: showcase, evidence labels + score strip, reasoning callout). Fix anything found. Delete the GPU spike Space (or keep private and asleep). | Evidence panel and callout live in both themes |
| 3 | `DocArtifact` table + `services/jobs.py` (runner, status, SSE progress) + persistence snapshot inclusion | Unit tests; artifact survives a Space restart |
| 4 | `services/structured.py` (JSON mode, pydantic, repair retry, citation dropping, guard) with LLM verifier as the interim checker | Contract tests with malformed and uncited outputs |
| 5 | `services/quota.py` governor + `/api/features` + feature flags; GPU gateway module with the spike's lessons (`duration` discipline, CPU fallback hook) | Governor blocks and falls back in tests; flags drive the UI |

## Phase 1: Feels like a product (days 6–12)

**Status (4 Dec 2026): Phases 0, 1 and 2 built and tested locally on feature branches; pushing day by day.** What changed from the TRD and the measured results are in [TRD §13](TRD.md#13-build-notes-what-changed-from-this-design-and-why).

| Day | Step | Done when |
|---|---|---|
| 6 | **R1** feedback: table, endpoint, Langfuse score, thumbs + reason UI | Feedback visible in Langfuse; UI in both themes |
| 7 | **R1** Quality page (aggregates) + `evals/review/` export | Page live with real data |
| 8 | **C1** suggested follow-ups (marker, retrieval filter, chips) | ≥ 90% answerable on a check set |
| 9 | **S1** brief backend (summary, key numbers, outline, questions, glossary) as an artifact | Every key number cites; cached per document |
| 10 | **S1** document home UI (brief, outline, suggested questions) | First-open experience replaces the empty chat |
| 11 | **S2** chunk spans at ingestion + backfill; span endpoint | Spans for all demo documents |
| 12 | **S2** pdf.js viewer with highlight in the evidence panel; **D3** Markdown export + print stylesheet | ≥ 95% highlight hit rate on the benchmark corpus |
| 13 | **D3** share links (create, read-only page, revoke) | Revoked link returns 404; guard applied |

## Phase 2: Talk (days 14–21)

| Day | Step | Done when |
|---|---|---|
| 14 | Spike: `kokoro-js` in a Web Worker inside Next.js; Hindi voice availability; model size and load time | Decision recorded in TRD §6 T4 |
| 15 | **T1** `/api/voice/transcribe` (Groq Whisper, limits, fallback) + `spoken` response mode (new, frozen modes untouched) | Tests; frozen-prompt test green |
| 16 | **T1** mic UI, waveform, transcript, sentence-streamed TTS | Median time to first audio < 2.5 s warm |
| 17 | **T2** hands-free loop with VAD, barge-in, echo handling | Interrupt stops audio < 300 ms |
| 18 | **T3** voice parity eval (synthesis, noise, WER, paired CIs) + Benchmarks section | Results published |
| 19 | **T4** language detection + English retrieval rewrite + answer-language rule (new pipeline version) | Hindi and Hinglish answers in the right language |
| 20 | **T4** Hindi TTS path (per the day-14 decision) | Hindi audio plays |
| 21 | **T4** Hindi parity eval (translated set, manual check) + Benchmarks section | Results published |

## Phase 3: Learn I (days 22–28)

| Day | Step | Done when |
|---|---|---|
| 22 | `training/` scaffolding (Kaggle notebooks, MLflow, Hub push, ONNX export, model-card template) | Dry run publishes a test model card |
| 23 | **M1** data generation (EN/HI/Hinglish) + labelled set | Dataset card written |
| 24 | **M1** train, export, compare with regex; wire behind a flag | Beats regex macro-F1; 0 benchmark misroutes |
| 25 | **C2** auto mode routing + route chip + override | Router eval published |
| 26 | **M2** verifier data (LLM-labelled pairs) + 200-pair human-checked test set | Dataset card written |
| 27 | **M2** train, export, agreement + latency report; swap into the agent self-check with LLM fallback on low confidence | ≥ 90% agreement, ≥ 10× faster |
| 28 | **M4** GLiNER entities on CPU + precision check on a labelled sample | Precision reported |

## Phase 4: See (days 29–36)

| Day | Step | Done when |
|---|---|---|
| 29 | **S3** graph build (entities, relations, merge, communities, verification) | Map artifact for every demo document |
| 30 | **S3** React Flow + ELK UI, click-to-passage, export | 100% cited nodes; `evals/maps` published |
| 31 | **S4** visual answer schemas + routing (flowchart, timeline, table) | Contract tests |
| 32 | **S4** renderers + Mermaid export | All three types render in both themes |
| 33 | **S5** number extraction with verbatim check + charts | Zero values that fail the string check |
| 34 | **U2** reading-level modes (new modes) + glossary hover in evidence | Readability metric drops with no groundedness loss |
| 35 | **U3** study mode: quiz + flashcards artifact | ≥ 95% verified answers |
| 36 | **U3** study UI (answer feedback, explanation with passage) | UI check both themes |

## Phase 5: Do and trust (days 37–43)

| Day | Step | Done when |
|---|---|---|
| 37 | **D1** actions + deadlines extraction, date normalisation | Precision ≥ 90% on labelled set |
| 38 | **D1** checklist UI + `.ics` export | Imports cleanly into Google Calendar and Outlook |
| 39 | **D2** template engine + contract review and paper digest | Each template has a small eval set |
| 40 | **D2** meeting notes and policy summary templates + UI | All four run end to end |
| 41 | **R2** coverage chips + confidence (calibrated) | Reliability diagram published |
| 42 | **R3** contradiction and gap finder + seeded test set | Precision ≥ 80% |
| 43 | **C3** answer cache with number/entity guard | False-hit rate < 1% |

## Phase 6: GPU features (days 44–47)

| Day | Step | Done when |
|---|---|---|
| 44 | Measure anonymous ZeroGPU behaviour on the real Space; decide server-side vs per-visitor (`@gradio/client`) | Decision recorded in TRD §3 |
| 44b | **C4** learn beyond the document: SSRF-safe fetch (shared with D5), search providers benchmarked, doc + web answers with separate citations, Settings switch, `evals/web` | Benchmark false-trigger rate and scores published; attribution and abstention measured; red-team page fails |
| 45 | **U1** page classification + VLM parsing on ZeroGPU + RapidOCR CPU fallback | Scanned demo document answers questions |
| 46 | **U1** figure/table chunks + `evals/scanned` | ≥ 90% of born-digital score |
| 47 | **S6** audio overview (script → verify → Kokoro on GPU/CPU → player with cited transcript) | Overview for every demo document |

## Phase 7: Learn II and ops (days 48–51)

| Day | Step | Done when |
|---|---|---|
| 48 | **M3** synthetic pairs from non-benchmark documents + hard negatives | Dataset card written |
| 49 | **M3** fine-tune + validation; benchmark once; ship only if better | Both numbers published either way |
| 50 | **M5** Models page + all model cards linked | Every model shows metrics vs baseline |
| 51 | **R4** nightly live evaluation workflow + Quality page trend | First nightly run green |
| 51b | **R5** job queue (bounded, priorities, fairness, idempotent, survives restarts) + per-minute rate limits with `Retry-After` + timeouts/retries/circuit breakers | Load test shows chat stays responsive during 10 concurrent scanned uploads |
| 51c | **R5** Redis backend (queue, limits, caches) behind `REDIS_URL`; docker-compose scaled profile (LB, 2 API replicas, worker, Redis, Postgres); Locust load test on both setups; ADR "why not Kafka" | p50/p95 and throughput published for single container vs scaled |

## Phase 8: Accounts and connectors (days 52–56)

| Day | Step | Done when |
|---|---|---|
| 52 | **D5** URL import with SSRF guard + trafilatura extraction + source URL in citations | SSRF tests pass; ≥ 90% clean text on the site test set |
| 53 | **A1** Auth.js (Google, GitHub) + API JWT check + `User` table + owner dependency | Anonymous mode unchanged; cross-owner access returns 404 |
| 54 | **A1** claim device data, sync across devices, delete account, Settings UI | Claim moves all rows; delete leaves nothing behind |
| 55 | **D6** Google Drive Picker (`drive.file`) + import endpoint | PDF, DOCX and Google Docs import end to end |
| 56 | Security pass on auth and connectors (tokens, CSRF, SSRF, guard on imported content) | Findings fixed and noted in the red-team report |

## Phase 9: Reach and launch (days 57–62)

| Day | Step | Done when |
|---|---|---|
| 57 | **D4** extension: side panel, page/PDF capture, upload, ask | Works in Edge and Chrome (unpacked) |
| 58 | **D4** YouTube transcript capture with timestamp citations; pairing or sign-in; voice in the side panel; Firefox build | Edge Add-ons + Firefox submission; Chrome ZIP release |
| 59 | Red-team suite extended to all new outputs; fix findings | Report published |
| 60 | Showcase refresh: README (both repos), demo GIFs/videos in both themes, architecture diagram | Media committed |
| 61 | Case study 2.0: what was measured, what changed, what failed | Linked from both READMEs |
| 62 | Release `v2.0.0`: release notes, tags in both repos, Benchmarks page snapshot | Release published |

## After 2.0

The next release starts from the [PRD roadmap](PRD.md#10-roadmap-after-20): 2.1 many documents (multi-document
chat, cross-document compare, workspace view, version compare, notebook, Notion connector), then 2.2 reach and privacy
(Telegram bot, personal-data scan), then 2.3 platform (API keys and SDK,
team spaces, more document languages, installable mobile app).
