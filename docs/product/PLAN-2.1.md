# DocuMind 2.1: Many documents (build plan)

Scope: PRD §10 "2.1: Many documents". Started 9 Dec 2026, on `feat/workspaces` stacked on `feat/visuals`.
Same rules as 2.0 (PLAN.md): every step ends with tests, an eval where the PRD promises a number, both themes in
the UI, and a feature flag so the web app hides what an older API doesn't serve. ₹0: free LLM tiers only.

## Already there (2.0 work)

- **Multi-document chat** (`services/library_search.py`, `_library_chat`): a chat over chosen documents or the whole
  library; each document searched cheaply, the pool reranked once; citations name the document. 2.1 adds
  collections as a scope and an eval for it.
- **Notion and Dropbox** import (feat/connectors, feat/dropbox). OneDrive needs a Microsoft app registration
  (Chandan); server-side YouTube import waits for a reliable free path (PRD).

## Data model

| Table | Columns | Notes |
|---|---|---|
| `collections` | id, client_id, name, description, created_at, updated_at | Owner = X-Client-Id after the account middleware (A1), like documents |
| `collection_documents` | collection_id, document_id, added_at | A document can be in several collections; deleting a document removes its rows |
| `documents` | + `previous_id` | Version compare: v2 points at v1 |
| `pins` | id, client_id, collection_id?, kind (answer / passage), message_id?, doc_id?, chunk_id?, text, note, created_at | The notebook; the pinned text is copied, so it survives a deleted chat |

Collection-level artifacts (cross-document map, notebook report) use `DocArtifact` with `doc_id = "collection:<id>"`,
so jobs, caching, progress and the queue work unchanged.

## Phases

### A. Collections and the workspace view

| Step | Done when |
|---|---|
| A1 Collections API: create, rename, delete, add/remove documents, list with counts; owner-only (404 otherwise) | Tests incl. cross-owner 404; deleting a document or a collection leaves no orphan rows; pruning and snapshots include them |
| A2 Library chat scoped to a collection (`sources = "collection:<id>"`), documents resolved at question time | A chat over a collection answers from its documents only |
| A3 Global search over a collection or the library: passages with document and page, no LLM call | p50 under 1 s for 10 documents on the Space |
| A4 Workspace view (web): collections list, a collection's documents, recent chats and views, search box, "chat with this collection" | Both themes; works on a phone width |
| A5 Cross-document eval: questions whose answer is in one of several documents, and questions that need two | Right document in the top 5 ≥ 90%; two-document questions report both-in-top-5 |

### B. Cross-document compare

| Step | Done when |
|---|---|
| B1 `compare` artifact for two documents (+ optional topic): aligned rows (topic, what A says, what B says, difference), each side cited in its own document, through services/structured.py | Contract tests; nothing uncited shown |
| B2 Compare UI: pick two documents (or two in a collection), table with citations opening the source viewer | Both themes |
| B3 Eval: seeded pairs (a policy and an edited copy with known differences) | Recall of seeded differences ≥ 80%, no invented difference |

**Status (9 Dec): B1-B3 done.**
- The `compare` artifact is stored on document A, with `{"with": B, "topic"?}`. B must be A's owner's own document or a shared sample.
- Two paths:
  - **Near-copies**, where at least 60% of sentences are shared word for word: sentence by sentence, reusing version compare's review.
  - **Different documents:** passages are paired by embedding similarity, then compared by the model through `structured.generate`. Each side cites only its own document, rows whose text both documents share word for word are dropped, and pure rewording goes to the review.
- Eval (`evals/compare/run.py`, seeded copies of the NIST CSF and Northwind):
  - near-copy path: recall 17/17 = 100%, 0 invented, 0 rewordings reported;
  - model-only path forced onto the same pairs (`--model-only`): recall 58.8%, 1 invented at first, so near-copies never take it; 17/17 and 0 invented after the 15 Dec fixes.
- Genuinely different documents now have an answer key too (`evals/compare/rewritten.py`, 15 Dec): 14/14 found; long files 35 of 39 (90%); held out 28/28; long and held out 24 of 28 (86%); 0 invented. Every side is citation-checked and verified, and one-sided rows show the closest passage checked.

### C. Version compare

| Step | Done when |
|---|---|
| C1 Upload as a new version of a document (`previous_id`); the version chain in the API | Tests |
| C2 Deterministic diff by section and sentence (difflib over page texts): added, removed, changed, moved | Unit tests on synthetic edits |
| C3 "Does it matter": each change classified (numbers, dates, obligations, scope, wording) and explained in one line, cited in both versions; wording-only changes grouped | Seeded eval: material changes recall ≥ 90%, wording changes never called material |
| C4 Changes UI: side by side, filter material / all | Both themes |

**Status (9 Dec): C1-C4 done.**
- Chains are linked after upload: `PUT /api/documents/{id}/previous`, with `GET …/versions` for the chain. Chains are linear, same owner only and loop-free; deleting a version joins its neighbours.
- The comparison is the `changes` artifact on the newer version (`{"against": older_id}`). It may only compare within one chain, because the builder runs without a caller.
- Eval (`evals/versions/run.py`, seeded edits on the NIST CSF and Northwind texts):
  - material recall 22/22 = 100%;
  - wording seeds called material: 0 of 16;
  - every seed found, and 0 changes outside the seeds.
- A model judges rewording and writes the explanations. It can't downgrade a number, date, duty or scope change. Format-only edits never reach it.
- Long sentences are shown to the model windowed around the edit. An edit past character 600 was missed before this fix.

### D. Notebook

| Step | Done when |
|---|---|
| D1 Pins API: pin an answer or a passage (copied text, source kept), note, unpin, list per collection or all | Tests incl. owner-only |
| D2 Pin buttons on answers and passages; notebook view | Both themes |
| D3 "Write a report from my pins": a cited report built only from the pinned text (structured.py, every sentence cited to a pin), Markdown/PDF export like D3 | Every sentence cites a pin; eval on 3 seeded notebooks |

**Status (9 Dec): D1-D3 done.**
- Pins (`/api/pins`) copy the text: an answer keeps its question and cited passages, a passage keeps its document and page.
- Pins belong to a collection's notebook or the general one, and are owner-only. They're claimed with the account, removed when the account is deleted, and pruned after a quiet week like chats. A deleted collection's pins move to the general notebook.
- The report (`POST /api/pins/report`) goes through `structured.generate`. Uncited and unsupported sentences are dropped. The reader's notes steer the report and are never cited.
- Eval (`evals/notebook/run.py`, 3 seeded notebooks from the benchmark corpus):
  - 30 of 30 sentences cite pins and are backed by them (eval queue, 11 Dec; an earlier run had 28 of 28, 27 fully and 1 partly);
  - in one notebook the in-pipeline verifier failed, so its sentences were kept unverified;
  - the deliberately off-topic pin got its own short section.

### E. Cross-document map

| Step | Done when |
|---|---|
| E1 `map` for a collection: per-document concept maps merged (entity names normalised across documents), edges keep their document citations, cross-document links highlighted | 100% cited nodes; merges spot-checked |
| E2 Map view for a collection (reuses the S3 React Flow view, nodes coloured by document) | Both themes |

**Status (10 Dec): E1-E2 done.**
- The collection map (`GET/POST /api/collections/{id}/map`) merges the documents' own cached maps, so it costs no new model calls once each document is mapped. POST starts the missing maps, at most 12 documents.
- Concepts merge across documents by normalised name, acronym, or embedding similarity of at least 0.9 (never when the numbers differ).
- Citations keep their documents. A concept or link found in two or more documents is marked shared.
- Spot-check on CSF + AI RMF + Northwind (`evals/collection_map/spotcheck.md`): 57 concepts and 55 links, all cited. Of the 3 shared concepts, 2 are the same thing; GOVERN joins two same-named functions, shown with both descriptions.
- Web view `/collections/{id}/map`:
  - nodes coloured by document (the 3 largest get colours, the rest grey), with shared concepts in ink plus a count badge;
  - a "What connects them" filter, which phones start in;
  - a detail panel with each document's description and its cited pages.

### F. Ship

Red team (evals/redteam/surfaces.py) extended to compare, version compare and notebook reports; TRD notes with the
measured numbers; PRs per phase after the 2.0 stack has shipped.

## Order

A first (everything else hangs off collections), then C (version compare: most useful for real documents), B, D, E.
