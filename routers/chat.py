"""
routers/chat.py — DocuMind v2

New vs v1:
  - mode="agent"  → runs the LangGraph research agent (services/graph_agent.py):
                    plan → retrieve → grade → [rewrite] → answer → verify
  - mode="rag"    → runs the improved hybrid retrieval + reranking pipeline
  - Query rewriting (HyDE + multi-query) happens transparently in both modes
  - Sources now include rerank_score and rrf_score for transparency
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from config import UPLOAD_DIR
from models.database import (
    ChatSession,
    Document,
    Feedback,
    Message,
    SessionLocal,
    ShareLink,
    get_db,
    utc_iso,
)
from services import about as about_documind
from services import (  # some modules register their feature flags at startup
    access,
    admission,
    answer_cache,
    coverage,
    date_passages,
    deeper,
    extraction,
    features,
    followups,
    illustrate,
    image_docs,
    library_questions,
    page_maker,
    rag_settings,
    research,
    routing,
    tracing,
    visual,
    web_lookup,
)
from services.access import readable_by
from services.conversation import (
    LEVEL_RULES,
    prepare_turn,
    search_text,
    smalltalk_kind,
    smalltalk_reply,
)
from services.demo import is_demo, visible_to
from services.graph_agent import run_graph_agent
from services.injection import GuardedStream, passage_flags
from services.limits import check_and_count
from services.llm import build_messages, stream_response
from services.llm_router import AllProvidersFailed
from services.query_rewriter import rewrite_and_expand
from services.retrieval import retrieve_hybrid

router = APIRouter(prefix="/api/chat", tags=["chat"])
logger = logging.getLogger(__name__)
UNAVAILABLE = "[The language model is unavailable right now. Please try again.]"

# How a refusal starts. An answer is held back only while its first words could still be one of these, so a second
# look (services/deeper.py) can replace it before anything shows; any other answer streams as before.
_REFUSAL_STARTS = ("i cannot find", "i can't find", "i could not find", "i couldn't find", "the document does not",
                   "the document doesn't", "the provided document does not", "the provided document doesn't",
                   "your documents don't", "your documents do not", "जानकारी", "jaankari")


def _may_refuse(text: str) -> bool:
    t = text.lstrip(" *_>\n").lower()
    return any(r.startswith(t) or t.startswith(r) for r in _REFUSAL_STARTS)


def _second_look(question: str, final: str, chunks: list[dict], response_mode: str, turn) -> str | None:
    """A reasoned answer in place of a refusal, when the passages bear on the question (services/deeper.py)."""
    if final == UNAVAILABLE or not chunks or not features.enabled("second_look") or not web_lookup.found_nothing(question, final):
        return None
    return deeper.answer(question, chunks, response_mode, turn)


def _about_reply(question: str, turn) -> str:
    rule = ""
    if turn.language != "en":
        from services.language import rule as language_rule

        rule = language_rule(turn.language)
    return about_documind.reply(question, rule)


class ChatRequest(BaseModel):
    query:       str
    document_id: str | None = None # one document; leave it out for a chat across documents (the new chat screen)
    document_ids: list[str] | None = None  # that chat's chosen documents; none chosen = the whole library
    collection_id: str | None = None       # 2.1: a chat over a collection (its documents at question time)
    session_id:  str | None = None
    mode:        str = "rag"       # "rag" | "agent" | "auto" (C2: DocuMind picks, see services/routing.py)
    # HyDE is off by default: the retrieval benchmark (evals/benchmark) showed no gain once
    # results are reranked, and it costs one LLM call per question.
    use_hyde:    bool = False      # enable HyDE query rewriting
    use_multi_query: bool = False  # enable multi-query expansion (slower, higher recall)
    voice:       bool = False      # asked by voice (T1): a short, plain answer that reads well aloud
    language:    str | None = None # T4: from speech-to-text ('hi', 'en'); typed questions are detected
    level:       str = "standard"  # U2 reading level: simple | standard | expert
    web:         bool = True       # C4: look up what the document doesn't cover (the Settings switch turns it off)
    notion:      bool = True       # connectors: this chat may look in the person's Notion (the composer's switch)


@router.post("/")
def chat(
    req: ChatRequest,
    request: Request,
    x_client_id: str | None = Header(None),
    db: Session = Depends(get_db),
):
    """Answer a question, streamed. Holds one of this process's answer slots until the stream ends
    (services/admission.py): when all are busy, a fast 503 "try again" instead of everyone slowing down."""
    release = admission.enter()
    try:
        response = _answer(req, request, x_client_id, db)
    except BaseException:
        release()
        raise
    if isinstance(response, StreamingResponse):
        response.body_iterator = admission.release_after(response.body_iterator, release)
    else:
        release()
    return response


def _answer(req: ChatRequest, request: Request, x_client_id: str | None, db: Session):
    if not req.document_id:
        return _library_chat(req, request, x_client_id, db)
    # The document must be the caller's own, a shared demo document, or in a collection they're a member of.
    doc = db.query(Document).filter(Document.id == req.document_id, readable_by(x_client_id)).first()
    if not doc:
        raise HTTPException(404, "Document not found")
    # End this read before the limits take their own connection: holding one while waiting for a second can
    # deadlock the pool under load. Objects stay loaded (expire_on_commit=False).
    db.commit()
    check_and_count("answer", x_client_id, request.client.host if request.client else None)

    settings      = rag_settings.effective(db, x_client_id)       # this visitor's own settings
    top_k         = settings["top_k"]
    temperature   = settings["temperature"]
    response_mode = settings["response_mode"]
    if req.voice:
        response_mode = "concise"   # "2-3 sentences": right for listening (plus the spoken rule below)

    # ── Session management ──
    session_id = req.session_id
    history: list[dict] = []
    if session_id:
        # Only the owner may continue a session; this also blocks guessing other users' IDs.
        _get_owned_session(db, session_id, x_client_id)
        history = _recent_history(db, session_id)
    else:
        session_id = str(uuid.uuid4())
        session = ChatSession(
            id=session_id,
            title=req.query[:60],
            document_id=req.document_id,
            client_id=x_client_id,
        )
        db.add(session)
        db.commit()

    # Created once the session id is known, so every turn of a conversation (including
    # the first) groups under one Langfuse session.
    trace = tracing.RequestTrace(
        f"chat.{req.mode}",
        user_id=tracing.anonymous_user(x_client_id),
        session_id=session_id,
        input={"query": req.query, "document_id": req.document_id, "mode": req.mode},
    )
    from services import distill

    trace.distill = distill.links(db, x_client_id, session_id, doc)
    tracing.bind(trace)  # retrieval below runs in this context; streaming re-binds per step

    # Save user message
    db.add(Message(
        id=str(uuid.uuid4()),
        session_id=session_id,
        role="user",
        content=req.query,
    ))
    db.commit()

    # Small talk gets a fixed on-topic reply; follow-ups become self-contained questions for search,
    # and opinion questions may end with a labelled reasoning section (services/conversation.py).
    turn = prepare_turn(req.query, history, req.language)
    turn.spoken = req.voice
    turn.level = req.level if req.level in ("simple", "standard", "expert") else "standard"

    # C2 auto mode: M1 decides how to answer; the choice and its reason go to the UI as a chip.
    route = None
    if req.mode == "auto":
        route = routing.decide(req.query, turn, _brief_ready(db, doc))
        if route.intent == "opinion" and not turn.reasoning:
            turn.reasoning = True
            turn.search = search_text(turn.search)
        elif route.intent == "visual":
            turn.visual = True
            turn.search = routing.search_text_for_visual(turn.search)
        if route.intent in ("summary", "visual") and not req.voice:
            response_mode = "detailed"
        trace.annotate({"route": route.route, "intent": route.intent, "intent_source": route.source})
    # Visuals 2: "add the deployment layer" / "make it a tree" right after a diagram revises that diagram.
    editing = _last_diagram(db, session_id) if history and not turn.smalltalk and visual.is_edit(req.query) else None
    if editing:
        turn.visual = True
        if route:
            route.route, route.intent, route.reason = "rag", "visual", "Editing the diagram above"
        elif req.mode != "rag":
            req.mode = "rag"
    # Visuals 2 pages: "make me an explainer of this" (or a change to the page just made) becomes a page job.
    page_params = None
    if not editing and not turn.smalltalk and features.enabled("pages"):
        last_page = _last_page(db, session_id) if history else None
        if last_page and page_maker.is_edit(req.query):
            page_params = {"style": last_page["style"], "topic": last_page["topic"], "base": last_page["artifact_id"],
                           "change": req.query[:500]}
        elif page_maker.wants_page(req.query):
            page_params = {"style": page_maker.style_for(req.query), "topic": req.query[:500], "language": turn.language}
        if page_params and route:
            route.route, route.intent = "rag", "visual"
            route.reason = "Generated page: written from the document, every fact checked against it"
    # Visuals 2 images: "draw an image of …" is an AI illustration, labelled as such (never a source of facts).
    image_ask = not editing and not page_params and not turn.smalltalk and illustrate.wants_image(req.query)
    if image_ask and route:
        route.route, route.intent, route.reason = "rag", "visual", "AI illustration: a picture, not facts from the document"
    mode = route.route if route else req.mode
    pre = route.marker() if route else ""
    route_json = route.to_json() if route else None

    if (asked_about := about_documind.asks_about(req.query)) or turn.smalltalk:
        reply = _about_reply(req.query, turn) if asked_about else smalltalk_reply(turn.smalltalk, doc.filename, turn.language)

        def smalltalk_generate():
            yield pre + reply
            mid = _save_assistant_message(session_id, reply, [], mode="smalltalk", trace_id=trace.trace_id,
                                          route=route_json)
            yield f"\n⟦trace {_dumps({**trace.finish(output=reply), 'message_id': mid})}⟧\n"
            yield f"\n__SESSION_ID__{session_id}__SOURCES__[]"

        return StreamingResponse(tracing.iterate_with_trace(trace, smalltalk_generate()), media_type="text/plain")
    # Connectors: "is my Notion connected?" is answered from the real connection, not searched for.
    from services.connectors import assistant as connector_assistant

    status = connector_assistant.status_reply(x_client_id, req.query)
    if not status and library_questions.wants_list(req.query):
        status = _library_listing(db, x_client_id, None, None)
    if status:
        def status_generate():
            yield pre + status
            mid = _save_assistant_message(session_id, status, [], mode="connectors", trace_id=trace.trace_id, route=route_json)
            yield f"\n⟦trace {_dumps({**trace.finish(output=status), 'message_id': mid})}⟧\n"
            yield f"\n__SESSION_ID__{session_id}__SOURCES__[]"

        return StreamingResponse(tracing.iterate_with_trace(trace, status_generate()), media_type="text/plain")
    question = turn.question     # what the answer step sees
    search = turn.search         # what retrieval uses (opinion phrasing removed)
    # A chat that opened with "hi" is titled by its first real question instead.
    session_row = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if session_row and smalltalk_kind(session_row.title or ""):
        session_row.title = req.query[:60]
    # Always end the transaction: left open, it held this request's connection for the whole streamed answer
    # (the session closes only when the stream ends). Under load that pinned every connection and new
    # questions waited 15-30 s (found with a load test on 7 Dec 2026).
    db.commit()

    # ─────────────────────────────────────────
    #  BRIEF (auto mode, whole-document summary)
    # ─────────────────────────────────────────
    if mode == "brief":
        from config import INDEX_DIR
        from services import artifacts

        row = artifacts.find(db, doc.id, "brief")
        answer = routing.brief_answer(json.loads(row.payload), doc.id, str(INDEX_DIR)) if row and row.payload else None
        if answer is None:
            mode = "rag"
            if route:
                route.route, route.reason = "rag", routing.REASONS["summary"]
                pre, route_json = route.marker(), route.to_json()
        else:
            text, brief_sources = answer

            def brief_generate():
                yield pre + text
                mid = _save_assistant_message(session_id, text, brief_sources, mode="brief", trace_id=trace.trace_id,
                                              route=route_json)
                yield f"\n⟦trace {_dumps({**trace.finish(output=text), 'message_id': mid})}⟧\n"
                yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(brief_sources)}"

            return StreamingResponse(tracing.iterate_with_trace(trace, brief_generate()), media_type="text/plain")

    if page_params or image_ask:
        return _artifact_reply(db, doc, page_params, image_ask, req.query, x_client_id, session_id, trace, pre, route_json,
                               ip=request.client.host if request.client else None)
    if not editing and features.enabled("research") and research.wants_research(req.query):
        return _research_reply([doc], req.query, x_client_id, session_id, trace, web=req.web is not False, apps=bool(req.notion))

    # Visuals 2: "make it a tree" changes only the layout: the same checked diagram, no model call.
    new_layout = visual.relayout(req.query) if editing else None
    if new_layout:
        return _relayout_reply(editing, new_layout, session_id, trace, pre, route_json, mode="rag")

    # ─────────────────────────────────────────
    #  AGENT MODE
    # ─────────────────────────────────────────
    if mode == "agent":
        def agent_generate():
            if pre:
                yield pre
            # LangGraph research agent (services/graph_agent.py). Answer tokens stream as plain
            # text; progress and self-check results travel as ⟦step …⟧ / ⟦claims …⟧ markers that
            # the UI renders live and strips from the saved answer.
            answer_parts: list[str] = []
            agent_sources: list[dict] = []
            guard_notice: dict = {}
            for event in run_graph_agent(
                query=search,
                doc_id=req.document_id,
                history=history,
                temperature=temperature,
                reasoning=turn.reasoning,
                answer_question=question,
                spoken=turn.spoken,
                language=turn.language,
                level=turn.level,
            ):
                kind = event["type"]
                if kind == "token":
                    answer_parts.append(event["text"])
                    yield event["text"]
                elif kind == "step":
                    yield f"\n⟦step {_dumps(event)}⟧\n"
                elif kind == "claims":
                    trace.score_claims(event.get("claims"))
                    yield f"\n⟦claims {_dumps(event.get('claims'))}⟧\n"
                elif kind == "guard":
                    answer_parts[:] = [event["text"]]
                    guard_notice = event["notice"]
                    yield f"\n⟦guard {_dumps(event['notice'])}⟧\n"
                elif kind == "error":
                    answer_parts.append(f"\n[{event['text']}]")
                    yield f"\n[{event['text']}]"
                elif kind == "sources":
                    agent_sources = event["sources"]

            final = "".join(answer_parts).strip()
            trace.score_guard(guard_notice)
            if agent_sources:
                trace.score("top_relevance", max(s.get("rerank_score", 0) for s in agent_sources))
            cov = _coverage(req.query, final, agent_sources)
            if cov:
                yield f"\n⟦coverage {cov}⟧\n"
            added, web_payload = yield from _web_part(req, turn, question, final, cov, _doc_passages(agent_sources), owner=x_client_id)
            mid = _save_assistant_message(session_id, final + added, agent_sources, mode="agent", trace_id=trace.trace_id,
                                          route=route_json, coverage_json=cov, web_json=_dumps(web_payload) if web_payload else None)
            yield f"\n⟦trace {_dumps({**trace.finish(output=final), 'message_id': mid})}⟧\n"
            yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(agent_sources)}"

        return StreamingResponse(tracing.iterate_with_trace(trace, agent_generate()), media_type="text/plain")

    # ─────────────────────────────────────────
    #  RAG MODE  (hybrid retrieval + reranking)
    # ─────────────────────────────────────────

    # C3: the same first question (same numbers, names and settings) answered before? Then answer from it.
    cache_key = None
    if features.enabled("answer_cache") and not history:
        cache_key = answer_cache.settings_key("rag", response_mode, turn.language, turn.level, turn.spoken, turn.visual)
        hit = answer_cache.lookup(req.document_id, req.query, cache_key)
        if hit:
            def cached_generate():
                extra = hit["extra"]
                info = {"question": hit["question"], "similarity": hit["similarity"], "created_at": hit["created_at"]}
                yield pre + f"\n⟦cached {_dumps(info)}⟧\n"
                if extra.get("visual"):
                    yield f"\n⟦visual {_dumps(extra['visual'])}⟧\n"
                yield hit["answer"]
                extra["coverage"] = coverage.current(extra.get("coverage"))
                if extra.get("coverage"):
                    yield f"\n⟦coverage {_dumps(extra['coverage'])}⟧\n"
                trace.annotate({"cache": "hit", "similarity": hit["similarity"]})
                mid = _save_assistant_message(
                    session_id, hit["answer"], hit["sources"], mode="rag", trace_id=trace.trace_id, route=route_json,
                    visual=_dumps(extra["visual"]) if extra.get("visual") else None,
                    coverage_json=_dumps(extra["coverage"]) if extra.get("coverage") else None)
                yield f"\n⟦trace {_dumps({**trace.finish(output=hit['answer']), 'message_id': mid, 'cached': True})}⟧\n"
                yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(hit['sources'])}"

            return StreamingResponse(tracing.iterate_with_trace(trace, cached_generate()), media_type="text/plain")

    if turn.visual:
        # a diagram or table covers several parts of the document: five passages drew thin diagrams (8 Dec 2026)
        top_k = max(top_k, VISUAL_TOP_K)

    # Query rewriting — use HyDE embedding for retrieval, original for prompt
    rewritten = rewrite_and_expand(
        search,
        use_hyde=req.use_hyde,
        use_multi=req.use_multi_query,
    )
    retrieval_query = rewritten["hyde_query"]

    # Multi-query: retrieve for each sub-query, deduplicate by chunk_id
    if req.use_multi_query:
        all_chunks: dict[int, dict] = {}
        for sub_q in rewritten["sub_queries"]:
            for chunk in retrieve_hybrid(req.document_id, sub_q, top_k=top_k, rerank_query=search):
                cid = chunk["chunk_id"]
                if cid not in all_chunks or chunk.get("rerank_score", 0) > all_chunks[cid].get("rerank_score", 0):
                    all_chunks[cid] = chunk
        chunks = sorted(all_chunks.values(), key=lambda x: -x.get("rerank_score", x.get("rrf_score", 0)))[:top_k]
    else:
        try:
            # Always rerank against the user's real question, never the HyDE draft:
            # reranking on the draft cut Hit@1 from 0.90 to 0.69 in the benchmark.
            chunks = retrieve_hybrid(req.document_id, retrieval_query, top_k=top_k, rerank_query=search)
        except FileNotFoundError:
            raise HTTPException(404, "Document index not found. Please re-upload.")

    if editing:
        # the diagram's own passages first, in their old order (its citation numbers stay valid), then new ones
        chunks = _edit_passages(req.document_id, editing["sources"], chunks)
    elif not turn.visual and routing.whole_summary_turn(turn.question, turn.original):
        # "Give me the main points" has nothing to search for: its five best matches were five stray passages (figs in
        # religion, for the whole Wikipedia article). Passages from end to end instead (12 Dec 2026).
        chunks = _spread_passages(req.document_id) or chunks

    # Injection-hardened prompt: rules in the system message, passages fenced (services/injection.py).
    messages, fence = build_messages(question, chunks, response_mode, turn=turn)

    sources = [
        {
            "chunk_id":     c["chunk_id"],
            "page":         c["page"],
            "score":        round(c.get("rerank_score", c.get("rrf_score", c.get("score", 0))), 4),
            "rrf_score":    round(c.get("rrf_score", 0), 4),
            "rerank_score": round(c.get("rerank_score", 0), 4),
            "text":         c["chunk"][:300],
            **passage_flags(c["chunk"]),
            **({"kind": c["kind"]} if c.get("kind") else {}),          # U1: "table" / "figure" (AI-read)
        }
        for c in chunks
    ]

    def visual_generate():
        """S4: a cited flowchart / timeline / table, or None (then the text answer below)."""
        from services.injection import guard_output

        rule = ""
        if turn.language != "en":
            from services.language import rule as language_rule

            rule = language_rule(turn.language)
        v = visual.build(req.query if editing else question, chunks, rule, previous=editing["visual"] if editing else None)
        if v is None:
            return None
        report = guard_output(v["markdown"], chunks)
        if report.get("leaked"):
            return None
        return v, report

    def rag_generate():
        if pre:
            yield pre
        if turn.visual and features.enabled("visual_answers") and chunks:
            made = visual_generate()
            if made is not None:
                v, report = made
                final = report["text"]
                yield f"\n⟦visual {_dumps({k: v[k] for k in v if k != 'markdown'})}⟧\n"
                yield final
                visual_payload = {k: v[k] for k in v if k != "markdown"}
                mid = _save_assistant_message(session_id, final, sources, mode="rag", trace_id=trace.trace_id,
                                              route=route_json, visual=_dumps(visual_payload))
                if cache_key and not report.get("blocked_urls") and not report.get("images_removed"):
                    answer_cache.store(req.document_id, req.query, cache_key, final, sources, {"visual": visual_payload})
                yield f"\n⟦trace {_dumps({**trace.finish(output=final), 'message_id': mid})}⟧\n"
                yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(sources)}"
                return
        if doc.origin == "image" and features.enabled("image_docs"):
            # a picture: the answer model also sees it, for what OCR and the description don't cover
            tokens = image_docs.stream_with_picture(messages, os.path.join(UPLOAD_DIR, f"{doc.id}.pdf"), temperature)
        else:
            tokens = stream_response(messages, temperature)
        guarded = GuardedStream(tokens, chunks, fence)
        held = ""                                     # the first words, while they could still begin a refusal
        try:
            for piece in guarded:
                if held is None:
                    yield piece
                    continue
                held += piece
                if not _may_refuse(held):
                    yield held
                    held = None
            # Saved history keeps the guarded text (images removed, unknown links disabled).
            final = guarded.report["text"]
            if held is not None:
                looked = _second_look(question, final, chunks, response_mode, turn)
                final = looked or final
                yield final if looked else held
        except AllProvidersFailed as e:
            # Every free model is rate-limited: end the answer with a clear notice instead of dropping the
            # connection. Text streamed before the failure never passed the output guard, so it isn't saved.
            logger.error("answer failed: %s", e)
            final = UNAVAILABLE
            yield f"{held or ''}\n{UNAVAILABLE}"
        if guarded.report and guarded.needs_notice:
            yield f"\n⟦guard {_dumps(guarded.notice())}⟧\n"
        if guarded.report:
            trace.score_guard(guarded.notice())
        if chunks:
            trace.score("top_relevance", max(c.get("rerank_score", 0) for c in chunks))
        cov = _coverage(req.query, final, sources) if final != UNAVAILABLE else None
        if cov:
            yield f"\n⟦coverage {cov}⟧\n"
        added, web_payload = yield from _web_part(req, turn, question, final, cov, chunks, owner=x_client_id)
        mid = _save_assistant_message(session_id, final + added, sources, mode="rag", trace_id=trace.trace_id, route=route_json,
                                      coverage_json=cov, web_json=_dumps(web_payload) if web_payload else None)
        # Only clean answers are remembered: not a failure, not one the output guard had to change, and not one
        # with a gap (a cached "the document doesn't say" would skip the web step; web results also age).
        if cache_key and final != UNAVAILABLE and guarded.report and not guarded.needs_notice and \
                web_lookup.gap(question, final, cov) is None:
            answer_cache.store(req.document_id, req.query, cache_key, final, sources,
                               {"coverage": json.loads(cov) if cov else None})
        yield f"\n⟦trace {_dumps({**trace.finish(output=final), 'message_id': mid})}⟧\n"
        yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(sources)}"

    return StreamingResponse(tracing.iterate_with_trace(trace, rag_generate()), media_type="text/plain")


_HISTORY_MESSAGES = 6        # last 3 exchanges
_HISTORY_CHARS = 2000        # per message, keeps the prompt small on the free tier


def _dumps(value) -> str:
    """json.dumps that also handles numpy scalars from the retriever."""
    return json.dumps(value, default=lambda v: v.item() if isinstance(v, np.generic) else v)


OVERVIEW_PASSAGES = 10


def _spread_passages(doc_id: str) -> list[dict]:
    """OVERVIEW_PASSAGES passages evenly from the start of the document to its end; [] without an index."""
    from config import INDEX_DIR
    from services.brief import _spread, load_chunks

    try:
        return _spread(load_chunks(doc_id, INDEX_DIR), OVERVIEW_PASSAGES)
    except FileNotFoundError:
        return []


def _get_owned_session(db: Session, session_id: str, client_id: str | None) -> ChatSession:
    """Return the session if this client owns it, else 404 (never reveal that it exists)."""
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if session is None or client_id is None or session.client_id != client_id:
        raise HTTPException(404, "Session not found")
    return session


def _artifact_reply(db: Session, doc: Document, page_params: dict | None, image_ask: bool, query: str, owner: str | None,
                    session_id: str, trace, pre: str = "", route_json: str | None = None, ip: str | None = None) -> StreamingResponse:
    """Visuals 2: start a generated page (or its next version) or a picture as a background job, and answer with
    its card; the web app follows the job and opens the result."""
    from services import artifacts

    try:
        try:
            check_and_count("create", owner, ip)       # a page is a long model call: each visitor gets a fair share
        except HTTPException as e:
            raise artifacts.ArtifactError(429, str(e.detail)) from e
        if image_ask:
            if not illustrate.available():
                raise artifacts.ArtifactError(503, "AI illustrations aren't switched on on this server yet. Diagrams and "
                                                   "generated pages work: try “draw a diagram of …” or “make an explainer of …”.")
            row = artifacts.request(db, doc, "illustration", {"prompt": query[:300]}, client_id=owner)
            card = {"kind": "image", "artifact_id": row.id, "title": "AI illustration", "prompt": query[:300]}
            text = f"Drawing it. The picture is an {illustrate.LABEL.lower()}: it's decoration, not a source of facts."
        else:
            label = page_maker.LABEL[page_params["style"]].lower()
            row = artifacts.request(db, doc, "page", page_params, client_id=owner)
            card = {"kind": "page", "artifact_id": row.id, "style": page_params["style"], "topic": page_params["topic"],
                    "title": page_maker.LABEL[page_params["style"]], "base": page_params.get("base"), "change": page_params.get("change")}
            text = (f"Changing the {label}: the new version opens beside the chat when it's ready, and the earlier one is kept."
                    if page_params.get("base") else
                    f"Making your {label} from {doc.filename}. It opens beside the chat when it's ready (usually under a "
                    "minute); every fact in it is checked against the document and links to its passage.")
    except artifacts.ArtifactError as e:
        card, text = None, str(e)

    def gen():
        yield pre + (f"\n⟦visual {_dumps(card)}⟧\n" if card else "")
        yield text
        mid = _save_assistant_message(session_id, text, [], mode="page", trace_id=trace.trace_id, route=route_json,
                                      visual=_dumps(card) if card else None)
        yield f"\n⟦trace {_dumps({**trace.finish(output=text), 'message_id': mid})}⟧\n"
        yield f"\n__SESSION_ID__{session_id}__SOURCES__[]"

    return StreamingResponse(tracing.iterate_with_trace(trace, gen()), media_type="text/plain")


def _research_reply(docs: list[Document], query: str, owner: str | None, session_id: str, trace, *, web: bool,
                    apps: bool) -> StreamingResponse:
    """Deep research: report snapshots stream as the plan is researched (the web app redraws the report card)."""
    def gen():
        last = None
        yield "Researching: planning the questions, then reading your documents"
        yield f"{', the web' if web else ''}{' and your connected apps' if apps else ''}. Every sentence cites its source.\n"
        for snap in research.run(query, docs, owner, web=web, apps=apps):
            last = snap
            yield f"\n⟦visual {_dumps(snap)}⟧\n"
        text = research.markdown(last) if last and last["status"] == "done" else (last or {}).get("reason", "Research didn't find anything to report.")
        yield text
        mid = _save_assistant_message(session_id, text, [], mode="research", trace_id=trace.trace_id,
                                      visual=_dumps(last) if last and last["status"] == "done" else None)
        yield f"\n⟦trace {_dumps({**trace.finish(output=text[:500]), 'message_id': mid})}⟧\n"
        yield f"\n__SESSION_ID__{session_id}__SOURCES__[]"

    return StreamingResponse(tracing.iterate_with_trace(trace, gen()), media_type="text/plain")


def _extraction_reply(docs: list[Document], query: str, session_id: str, trace) -> StreamingResponse:
    """A table across documents: snapshots stream as each document's row arrives (the web app redraws the table)."""
    def gen():
        last = None
        yield f"Reading {len(docs[:extraction.MAX_DOCS])} document{'s' if len(docs) > 1 else ''}. Each cell is checked against its passage; an empty cell means the document doesn't say.\n"
        for snap in extraction.run(docs, query):
            last = snap
            yield f"\n⟦visual {_dumps(extraction.to_visual(snap))}⟧\n"
        if last is None:
            text = "I couldn't work out which columns you want. Name them, e.g. “extract the vendor, amount and due date from these invoices”."
            yield text
            visual_json = None
        else:
            text = extraction.markdown(last)
            yield text
            visual_json = _dumps(extraction.to_visual(last))
        mid = _save_assistant_message(session_id, text, [], mode="library", trace_id=trace.trace_id, visual=visual_json)
        yield f"\n⟦trace {_dumps({**trace.finish(output=text[:500]), 'message_id': mid})}⟧\n"
        yield f"\n__SESSION_ID__{session_id}__SOURCES__[]"

    return StreamingResponse(tracing.iterate_with_trace(trace, gen()), media_type="text/plain")


def _relayout_reply(editing: dict, layout: str, session_id: str, trace, pre: str = "", route_json: str | None = None,
                    mode: str = "rag") -> StreamingResponse:
    """Visuals 2: the same checked diagram in another layout: no model call."""
    v = visual.revise_layout(editing["visual"], layout)
    sources = editing["sources"]
    payload = {k: v[k] for k in v if k != "markdown"}

    def gen():
        yield pre + f"\n⟦visual {_dumps(payload)}⟧\n"
        yield v["markdown"]
        mid = _save_assistant_message(session_id, v["markdown"], sources, mode=mode, trace_id=trace.trace_id,
                                      route=route_json, visual=_dumps(payload))
        yield f"\n⟦trace {_dumps({**trace.finish(output=v['markdown']), 'message_id': mid})}⟧\n"
        yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(sources)}"

    return StreamingResponse(tracing.iterate_with_trace(trace, gen()), media_type="text/plain")


# ── Questions about the documents themselves (services/library_questions.py) ──

OVERVIEW_PASSAGES = 10


def _library_listing(db: Session, owner: str | None, collection_id: str | None, chosen: list[str] | None) -> str:
    """"What documents do I have?": the library (or this chat's documents), newest first, each with its brief's first line."""
    from services import artifacts

    if collection_id or chosen:
        docs = db.query(Document).filter(readable_by(owner), Document.id.in_(chosen or []))
    else:
        docs = db.query(Document).filter(visible_to(owner))
    docs = docs.order_by(Document.upload_date.desc()).limit(100).all()
    samples = [] if collection_id or chosen else [d for d in docs if is_demo(d)]
    docs = [d for d in docs if d not in samples]
    summaries = {}
    for d in docs[:40]:
        try:
            row = artifacts.find(db, d.id, "brief")
            first = next((s["text"] for s in json.loads(row.payload).get("summary") or [] if s.get("text")), "") if row and row.payload else ""
        except (artifacts.ArtifactError, ValueError, TypeError):
            first = ""
        if first:
            summaries[d.id] = first if len(first) <= 160 else first[:157].rsplit(" ", 1)[0] + "…"
    return library_questions.listing(docs, samples, summaries, collection=collection_id)


def _whole_document(db: Session, doc: Document) -> tuple[str | None, list[dict]] | None:
    """For "tell me about this document": (its brief as a cited answer or None, passages from end to end)."""
    from config import INDEX_DIR
    from services import artifacts
    from services.brief import _spread, load_chunks

    try:
        chunks = load_chunks(doc.id, INDEX_DIR)
    except FileNotFoundError:
        return None
    if not chunks:
        return None
    named = {"doc_id": doc.id, "doc_name": doc.filename}
    try:
        row = artifacts.find(db, doc.id, "brief") if _brief_ready(db, doc) else None
        brief = routing.brief_answer(json.loads(row.payload), doc.id, str(INDEX_DIR)) if row and row.payload else None
    except (artifacts.ArtifactError, ValueError):
        brief = None
    if brief:
        text, sources = brief
        return text, [{**s, "doc_id": doc.id, "filename": doc.filename} for s in sources]
    return None, [{**c, **named} for c in _spread(chunks, OVERVIEW_PASSAGES)]


def _overview_reply(about, ready: str | None, passages: list[dict], *, turn, response_mode: str, temperature: float,
                    session_id: str, trace):
    """The whole of one document: its brief if it has one (already checked), else written from passages across it."""
    doc = about.docs[0]
    lead = f"Going by your newest document, **{doc.filename}**:\n\n" if about.how == "newest" else ""
    sources = passages if ready else [
        {"chunk_id": c["chunk_id"], "page": c["page"], "doc_id": c["doc_id"], "filename": c["doc_name"], "score": 0, "rrf_score": 0,
         "rerank_score": 0, "text": c["chunk"][:300], **passage_flags(c["chunk"])} for c in passages]

    def gen():
        guarded = None
        if ready and turn.language == "en" and turn.level == "standard" and not turn.spoken:
            final = lead + ready
            yield final
        else:
            blocks = passages
            if ready:                                # another language or reading level: rewrite it from the passages
                from config import INDEX_DIR
                from services.brief import _spread, load_chunks

                blocks = [{**c, "doc_id": doc.id, "doc_name": doc.filename} for c in _spread(load_chunks(doc.id, INDEX_DIR), OVERVIEW_PASSAGES)]
            messages, fence = build_messages(f"Give an overview of the document “{doc.filename}”: what it is, its main points, and the "
                                             f"facts that matter.\n(They asked: {turn.original})", blocks,
                                             "concise" if turn.spoken else "detailed", turn=turn)
            guarded = GuardedStream(stream_response(messages, temperature), blocks, fence)
            if lead:
                yield lead
            try:
                yield from guarded
                final = lead + guarded.report["text"]
            except AllProvidersFailed as e:
                logger.error("answer failed: %s", e)
                final = UNAVAILABLE
                yield f"\n{UNAVAILABLE}"
            if ready:
                sources[:] = [{"chunk_id": c["chunk_id"], "page": c["page"], "doc_id": doc.id, "filename": doc.filename, "score": 0,
                               "rrf_score": 0, "rerank_score": 0, "text": c["chunk"][:300], **passage_flags(c["chunk"])} for c in blocks]
            if guarded.report and guarded.needs_notice:
                yield f"\n⟦guard {_dumps(guarded.notice())}⟧\n"
        mid = _save_assistant_message(session_id, final, sources, mode="library", trace_id=trace.trace_id)
        yield f"\n⟦trace {_dumps({**trace.finish(output=final), 'message_id': mid})}⟧\n"
        yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(sources)}"

    return StreamingResponse(tracing.iterate_with_trace(trace, gen()), media_type="text/plain")


def _last_page(db: Session, session_id: str) -> dict | None:
    """The generated page in this chat's latest answer ({"artifact_id", "style", "topic"}), if it finished."""
    from models.database import DocArtifact

    row = (db.query(Message).filter(Message.session_id == session_id, Message.role == "assistant")
           .order_by(Message.created_at.desc()).first())
    try:
        v = json.loads(row.visual) if row and row.visual else None
    except (TypeError, ValueError):
        return None
    if not isinstance(v, dict) or v.get("kind") != "page":
        return None
    art = db.get(DocArtifact, v.get("artifact_id") or "")
    return v if art is not None and art.status == "ready" else None


def _last_diagram(db: Session, session_id: str) -> dict | None:
    """The diagram in this chat's latest answer, with the passages it cites ({"visual", "sources"}), or None."""
    row = (db.query(Message).filter(Message.session_id == session_id, Message.role == "assistant")
           .order_by(Message.created_at.desc()).first())
    if not row or not row.visual:
        return None
    try:
        v = json.loads(row.visual)
        sources = json.loads(row.sources or "[]")
    except (TypeError, ValueError):
        return None
    if not isinstance(v, dict) or v.get("kind") != "diagram" or not isinstance(sources, list):
        return None
    v["markdown"] = visual.markdown(v)
    return {"visual": v, "sources": sources}


_EDIT_PASSAGES = 10
VISUAL_TOP_K = 8


def _edit_passages(doc_id: str, previous: list[dict], fresh: list[dict]) -> list[dict]:
    """Passages for revising a diagram: the ones it cited (same order, so [n] still means the same passage), then
    newly retrieved ones for what's being added, up to 10."""
    from services.brief import load_chunks

    try:
        by_id = {c["chunk_id"]: c for c in load_chunks(doc_id)}
    except (FileNotFoundError, KeyError, ValueError):
        return fresh
    old = []
    for s in previous:
        c = by_id.get(int(s.get("chunk_id", -1))) if str(s.get("chunk_id", "")).lstrip("-").isdigit() else None
        if c is None:
            return fresh          # a passage is gone (document re-indexed): start from fresh passages
        old.append({**c, "rerank_score": s.get("rerank_score", 0), "rrf_score": s.get("rrf_score", 0)})
    seen = {c["chunk_id"] for c in old}
    return old + [c for c in fresh if c["chunk_id"] not in seen][: max(0, _EDIT_PASSAGES - len(old))]


def _recent_history(db: Session, session_id: str) -> list[dict]:
    """Last few user/assistant turns of a session, oldest first, in chat-message format."""
    rows = (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at.desc())
        .limit(_HISTORY_MESSAGES)
        .all()
    )
    return [
        {"role": m.role, "content": m.content[:_HISTORY_CHARS]}
        for m in reversed(rows)
        if m.role in ("user", "assistant") and m.content
    ]


def _coverage(question: str, answer: str, sources: list[dict]) -> str | None:
    """R2: which parts of a multi-part question the answer covers (JSON), or None."""
    if not features.enabled("coverage") or not answer.strip():
        return None

    try:
        rep = coverage.report(question, answer, sources)
    except Exception:  # noqa: BLE001  (coverage is extra information; never break an answer for it)
        logger.exception("coverage failed")
        return None
    return _dumps(rep) if rep else None


WEB_LABEL = "**From the web** · not from your document"
NOTION_LABEL = "**From your Notion** · not from your document"     # connectors: the Notion pilot
APPS_LABEL = "**From your connected apps** · not from your document"  # connectors: Notion, Linear, Jira, Confluence
WEB_NOTHING = "I also searched the web but found nothing reliable about this."
WEB_NOTHING_ALONE = "I looked in your documents and on the web but found nothing reliable about this."
WEB_DOWN = "I tried to look this up on the web, but web search isn't available right now."


def _doc_passages(srcs: list[dict]) -> list[dict]:
    """Agent sources carry 300 characters; the web step wants the full passages to tie its answer back."""
    from services import sources as source_store

    out = []
    for s in srcs[:2]:
        try:
            c = source_store.chunk(s["doc_id"], s["chunk_id"]) if s.get("doc_id") else None
        except (FileNotFoundError, IndexError, KeyError):
            c = None
        out.append({"chunk": c["text"] if c else s.get("text", ""), "page": s.get("page")})
    return out


def _named_in(req, doc_chunks: list[dict]) -> str:
    """The documents behind an answer, by name and opening text: what tells "Northwind Analytics" in a fictional review
    apart from a real company with that name (services/web_lookup.py)."""
    from services import sources as source_store

    ids = list(dict.fromkeys([i for i in [getattr(req, "document_id", None), *(c.get("doc_id") for c in doc_chunks)] if i]))[:2]
    out = []
    db = SessionLocal()
    try:
        for doc_id in ids:
            doc = db.query(Document).filter(Document.id == doc_id).first()
            try:
                first = source_store.chunk(doc_id, 0)["text"][:900]
            except (FileNotFoundError, IndexError, KeyError, TypeError):
                first = ""
            out.append(f"{doc.filename if doc else ''}\n{first}".strip())
    except Exception:  # noqa: BLE001  (a better comparison is a bonus; never break a lookup for it)
        logger.exception("could not read the documents' openings")
    finally:
        db.close()
    return "\n\n".join(o for o in out if o)


def _web_part(req, turn, question: str, final: str, cov: str | None, doc_chunks: list[dict], owner: str | None = None,
              alone: bool = False):
    """
    C4: after the document's answer, look up what it doesn't cover. Yields stream pieces (a "searching" marker,
    the result marker, the labelled text); returns (text appended to the answer, ⟦web⟧ payload) or ("", None).

    Connectors: when this owner's Notion is connected (and its read tools are Allowed), Notion is asked first, when
    the document has a gap or the question mentions Notion; the web is searched only if Notion didn't answer. The
    same ⟦web⟧ marker carries it, with origin "notion".
    """
    if not (final and final != UNAVAILABLE):
        return "", None
    found = web_lookup.gap(question, final, cov)
    partial = found[1] if found else True
    ask, look_up = question, turn.search
    if found and partial and turn.language == "en":
        # "Who is Sam, and what is X?" with only X missing: asked in full, the web answered with some other Sam
        ask, look_up, partial = web_lookup.narrow(question, turn.search, final)
    rules = [LEVEL_RULES[turn.level]] if turn.level in LEVEL_RULES else []
    if turn.language != "en":
        from services.language import rule as language_rule

        rules.append(language_rule(turn.language))
    from services.connectors import apps_search

    apps = apps_search.ready_apps(owner) if getattr(req, "notion", True) else []
    if apps and (found or apps_search.mentions_app(question)):
        origin = "notion" if apps == ["notion"] else "apps"
        yield f"\n⟦web {_dumps({'status': 'searching', 'origin': origin})}⟧\n"
        try:
            res = apps_search.lookup(owner, ask, look_up, doc_chunks, partial=partial,
                                     extra_rules="\n".join(rules), doc_answer=final)
        except Exception:  # noqa: BLE001  (connected apps are extra; never break an answer for them)
            logger.exception("connected apps lookup failed")
            res = {"status": "unavailable"}
        if res.get("status") == "answered":
            payload = {k: v for k, v in res.items() if k != "text"}
            label = NOTION_LABEL if res.get("origin") == "notion" else APPS_LABEL
            text = f"\n\n{label}\n\n{res['text']}"
            yield f"\n⟦web {_dumps(payload)}⟧\n"
            yield text
            return text, payload
        if not (found and req.web and web_lookup.enabled()):
            yield f"\n⟦web {_dumps({'status': 'nothing_found', 'origin': origin, 'sources': []})}⟧\n"
            return "", None
    if not (req.web and web_lookup.enabled() and found):
        return "", None
    yield f"\n⟦web {_dumps({'status': 'searching'})}⟧\n"
    try:
        # Only the question leaves the server: the standalone search text (follow-ups resolved, Hindi translated).
        # A partial answer goes to the model (not to the search provider) so it explains only what's missing.
        res = web_lookup.lookup(ask, look_up, doc_chunks, partial=partial, extra_rules="\n".join(rules),
                                doc_answer=final, context=_named_in(req, doc_chunks))
    except Exception:  # noqa: BLE001  (the web is extra; never break an answer for it)
        logger.exception("web lookup failed")
        res = {"status": "unavailable", "sources": [], "providers": [], "text": ""}
    nothing = WEB_NOTHING_ALONE if alone else WEB_NOTHING          # alone: no answer above it to say "also" after
    if res.get("namesake"):                                         # the web only knows others with that name
        nothing = web_lookup.namesake_note(res["namesake"], alone)
    body = res["text"] if res["status"] == "answered" else nothing if res["status"] == "nothing_found" else WEB_DOWN
    payload = {k: v for k, v in res.items() if k != "text"}
    text = f"\n\n{WEB_LABEL}\n\n{body}"
    yield f"\n⟦web {_dumps(payload)}⟧\n"
    yield text
    return text, payload


def _brief_ready(db: Session, doc: Document) -> bool:
    from services import artifacts

    try:
        row = artifacts.find(db, doc.id, "brief")
    except artifacts.ArtifactError:          # brief feature turned off
        return False
    return bool(row and row.status == "ready")


def _save_assistant_message(session_id: str, content: str, sources: list, mode: str | None = None,
                            trace_id: str | None = None, route: str | None = None, visual: str | None = None,
                            coverage_json: str | None = None, web_json: str | None = None) -> str:
    """Store the answer; returns its id (sent to the client in the trace marker, used for feedback)."""
    message_id = str(uuid.uuid4())
    db = SessionLocal()
    try:
        db.add(Message(
            id=message_id,
            session_id=session_id,
            role="assistant",
            content=content,
            sources=_dumps(sources),
            mode=mode,
            trace_id=trace_id,
            route=route,
            visual=visual,
            coverage=coverage_json,
            web=web_json,
        ))
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if session:
            session.message_count += 2
            session.updated_at = datetime.now(timezone.utc)
        db.commit()
    finally:
        db.close()
    return message_id


# ── Suggested follow-ups (C1) ──

@router.get("/messages/{message_id}/followups")
def message_followups(message_id: str, x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    """2-3 answerable next questions for one answer; computed once, then cached on the message."""
    msg = db.query(Message).filter(Message.id == message_id, Message.role == "assistant").first()
    if not msg:
        raise HTTPException(404, "Answer not found")
    session = _get_owned_session(db, msg.session_id, x_client_id)
    if msg.followups is not None:
        return {"message_id": msg.id, **json.loads(msg.followups)}
    if msg.mode == "smalltalk":
        return {"message_id": msg.id, "kind": "next", "questions": []}
    question = (db.query(Message.content)
                .filter(Message.session_id == msg.session_id, Message.role == "user", Message.created_at <= msg.created_at)
                .order_by(Message.created_at.desc()).limit(1).scalar()) or ""
    passages = [{"chunk": s.get("text", ""), "page": s.get("page")} for s in json.loads(msg.sources or "[]") if s.get("text")]
    # A chat across documents has no single document: suggest from the one its answer leaned on most.
    doc_id = session.document_id or next((s.get("doc_id") for s in json.loads(msg.sources or "[]") if s.get("doc_id")), None)
    if not doc_id or not access.can_read(db, doc_id, x_client_id):     # 2.3: or no longer shared with them
        return {"message_id": msg.id, "kind": "next", "questions": []}
    db.commit()            # don't hold a pooled connection through the LLM call (see the answer stream above)
    result = followups.suggest(question, msg.content, passages, doc_id)
    msg.followups = json.dumps(result)
    db.commit()
    return {"message_id": msg.id, **result}


# ── Session endpoints (unchanged from v1) ──

@router.get("/sessions")
def get_sessions(x_client_id: str | None = Header(None), db: Session = Depends(get_db)):
    sessions = (
        db.query(ChatSession)
        .filter(ChatSession.client_id == x_client_id)
        .order_by(ChatSession.created_at.desc())
        .all()
    )
    return [
        {
            "id": s.id, "title": s.title, "document_id": s.document_id,
            "sources": (s.sources if s.sources == "all" or s.sources.startswith(COLLECTION) else json.loads(s.sources))
                       if s.sources else None,
            "collection_id": s.sources[len(COLLECTION):] if (s.sources or "").startswith(COLLECTION) else None,
            "created_at": utc_iso(s.created_at),
            "updated_at": utc_iso(s.updated_at),
            "message_count": s.message_count,
        }
        for s in sessions
    ]


@router.get("/sessions/{session_id}")
def get_session(
    session_id: str,
    x_client_id: str | None = Header(None),
    db: Session = Depends(get_db),
):
    _get_owned_session(db, session_id, x_client_id)
    messages = (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.created_at)
        .all()
    )
    votes = {f.message_id: f for f in db.query(Feedback).filter(Feedback.session_id == session_id,
                                                                  Feedback.client_id == x_client_id)}
    return [
        {
            "id": m.id, "role": m.role, "content": m.content,
            "sources": json.loads(m.sources) if m.sources else [],
            "created_at": utc_iso(m.created_at),
            "mode": m.mode,
            "route": json.loads(m.route) if m.route else None,
            "visual": json.loads(m.visual) if m.visual else None,
            "coverage": coverage.current(json.loads(m.coverage)) if m.coverage else None,
            "web": json.loads(m.web) if m.web else None,
            "feedback": {"rating": votes[m.id].rating, "reason": votes[m.id].reason} if m.id in votes else None,
        }
        for m in messages
    ]


@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: str,
    x_client_id: str | None = Header(None),
    db: Session = Depends(get_db),
):
    _get_owned_session(db, session_id, x_client_id)
    db.query(ShareLink).filter(ShareLink.session_id == session_id).delete()   # revoke any share link
    db.query(Feedback).filter(Feedback.session_id == session_id).delete()
    db.query(Message).filter(Message.session_id == session_id).delete()
    db.query(ChatSession).filter(ChatSession.id == session_id).delete()
    from services import distill

    distill.forget(db, "conversation", [session_id])     # and out of every future training set
    db.commit()
    distill.flush_soon()
    return {"success": True}


# ─────────────────────────────────────────────
#  CHATS ACROSS DOCUMENTS (the new chat screen)
# ─────────────────────────────────────────────

LIBRARY_EMPTY = "I cannot find this information in your documents."
LIBRARY_NOWHERE = "I cannot find this information in your documents or your connected apps."
MAX_LIBRARY_DOCS = 30
HOLD = 240          # characters of an answer from a weak match held back: every "I cannot find this" shows itself by then


COLLECTION = "collection:"          # ChatSession.sources for a chat over a collection (2.1)


def _library_chat(req: ChatRequest, request: Request, owner: str | None, db: Session):
    """
    A chat with no single document: it answers from the documents chosen for it, or from the whole library, and
    then (like any chat) from Notion or the web when they don't cover the question. Retrieval pools every document
    and reranks once (services/library_search.py); each citation names its document.
    """
    from services import library_search
    from services.connectors import assistant as connector_assistant

    check_and_count("answer", owner, request.client.host if request.client else None)
    settings = rag_settings.effective(db, owner)                     # this visitor's own settings
    top_k, temperature = settings["top_k"], settings["temperature"]
    response_mode = "concise" if req.voice else settings["response_mode"]

    if req.collection_id:                              # checked before anything is saved
        if access.find(db, req.collection_id, owner)[0] is None:
            raise HTTPException(404, "Collection not found")

    history: list[dict] = []
    if req.session_id:
        session_row = _get_owned_session(db, req.session_id, owner)
        session_id = session_row.id
        history = _recent_history(db, session_id)
        chosen = req.document_ids
        collection_id = req.collection_id or (session_row.sources[len(COLLECTION):]
                                              if (session_row.sources or "").startswith(COLLECTION) and req.document_ids is None else None)
        if chosen is None and session_row.sources and session_row.sources != "all" and not collection_id:
            chosen = json.loads(session_row.sources)
        if req.document_ids is not None or req.collection_id:
            session_row.sources = (COLLECTION + req.collection_id if req.collection_id
                                   else _dumps(req.document_ids) if req.document_ids else "all")
            db.commit()
    else:
        session_id = str(uuid.uuid4())
        chosen = req.document_ids
        collection_id = req.collection_id
        db.add(ChatSession(id=session_id, title=req.query[:60], document_id=None, client_id=owner,
                           sources=COLLECTION + collection_id if collection_id else _dumps(chosen) if chosen else "all"))
        db.commit()
    if collection_id:                                  # 2.1: the collection's documents as they are now
        from services import collections as coll

        member = access.find(db, collection_id, owner)[0] is not None
        chosen = [d.id for d in coll.documents(db, collection_id, owner)] if member else []

    trace = tracing.RequestTrace("chat.library", user_id=tracing.anonymous_user(owner), session_id=session_id,
                                 input={"query": req.query, "documents": len(chosen) if chosen else "all"})
    tracing.bind(trace)
    db.add(Message(id=str(uuid.uuid4()), session_id=session_id, role="user", content=req.query))
    db.commit()

    turn = prepare_turn(req.query, history, req.language)
    turn.spoken = req.voice
    turn.level = req.level if req.level in ("simple", "standard", "expert") else "standard"

    def respond(text: str, mode: str):
        def gen():
            yield text
            mid = _save_assistant_message(session_id, text, [], mode=mode, trace_id=trace.trace_id)
            yield f"\n⟦trace {_dumps({**trace.finish(output=text), 'message_id': mid})}⟧\n"
            yield f"\n__SESSION_ID__{session_id}__SOURCES__[]"
        return StreamingResponse(tracing.iterate_with_trace(trace, gen()), media_type="text/plain")

    if collection_id and not member:                   # an old chat, after leaving or the collection's deletion
        return respond("You can't ask this collection any more: it was deleted, or you're no longer in it.", "library")
    if collection_id and not chosen:                   # never fall back to the whole library
        return respond("This collection has no documents yet. Add some to it, then ask again.", "library")

    from services.connectors import apps_search
    from services.conversation import library_smalltalk_reply

    apps = apps_search.ready_apps(owner) if req.notion else []
    if about_documind.asks_about(req.query):
        return respond(_about_reply(req.query, turn), "about")
    if turn.smalltalk:
        names = [connector_assistant.NAMES[a][0] for a in apps if a in connector_assistant.NAMES]
        return respond(library_smalltalk_reply(turn.smalltalk, names, turn.language), "smalltalk")
    status = connector_assistant.status_reply(owner, req.query)
    if status:
        return respond(status, "connectors")

    # Questions about the documents themselves ("what have I uploaded?", "summarise this one"): which documents are
    # meant is worked out before anything is searched (services/library_questions.py).
    if library_questions.wants_list(req.query):
        return respond(_library_listing(db, owner, collection_id, chosen), library_questions.LIST_MODE)
    in_scope = db.query(Document).filter(readable_by(owner), Document.status == "indexed")
    in_scope = in_scope.filter(Document.id.in_(chosen)) if chosen else in_scope.filter(visible_to(owner))
    in_scope = in_scope.order_by(Document.upload_date.desc()).limit(MAX_LIBRARY_DOCS).all()
    in_scope.sort(key=is_demo)                                # samples last: "the newest" is one of their own
    answers = (db.query(Message).filter(Message.session_id == session_id, Message.role == "assistant")
               .order_by(Message.created_at.desc()).limit(6).all()) if req.session_id else []
    about = (library_questions.Focus() if apps and apps_search.mentions_app(req.query)
             else library_questions.focus(req.query, turn.question, in_scope, answers))
    if about.docs:
        chosen = [d.id for d in about.docs]
        req.web = False if about.how != "name" or about.overview else req.web      # it's about their own file
        if about.how in ("name", "position"):
            turn.question = req.query                         # the rewrite can lose the name ("What does CI stand for?")
    if about.overview:
        whole = _whole_document(db, about.docs[0])
        if whole and not (page_maker.wants_page(req.query) or illustrate.wants_image(req.query)):
            return _overview_reply(about, *whole, turn=turn, response_mode=response_mode, temperature=temperature,
                                   session_id=session_id, trace=trace)

    def library_docs() -> list[Document]:
        q = db.query(Document).filter(readable_by(owner), Document.status == "indexed")
        newest = Document.upload_date.desc()
        if chosen:
            return q.filter(Document.id.in_(chosen)).order_by(newest).limit(MAX_LIBRARY_DOCS).all()
        own = q.filter(Document.client_id == owner).order_by(newest).limit(MAX_LIBRARY_DOCS).all()
        # a newcomer's library is the samples; once they have a document of their own, those stay out of its answers
        return own or q.filter(visible_to(owner)).order_by(newest).limit(MAX_LIBRARY_DOCS).all()

    # Visuals 2 across the library: a diagram draws on every document (each citation names its document); a page or
    # picture is made from the one document that best matches what it's about, and the reply says which.
    editing = _last_diagram(db, session_id) if history and visual.is_edit(req.query) else None
    new_layout = visual.relayout(req.query) if editing else None
    if new_layout:
        return _relayout_reply(editing, new_layout, session_id, trace, mode="library")
    page_params = None
    if not editing and features.enabled("pages"):
        last_page = _last_page(db, session_id) if history else None
        if last_page and page_maker.is_edit(req.query):
            page_params = {"style": last_page["style"], "topic": last_page["topic"], "base": last_page["artifact_id"],
                           "change": req.query[:500]}
        elif page_maker.wants_page(req.query):
            page_params = {"style": page_maker.style_for(req.query), "topic": req.query[:500], "language": turn.language}
    image_ask = not editing and not page_params and illustrate.wants_image(req.query)
    if page_params or image_ask:
        from models.database import DocArtifact
        from services import library_search

        docs = library_docs()
        if not docs:
            return respond("Add a document to your library first: pages and pictures are made from a document.", "library")
        if page_params and page_params.get("base"):
            base = db.get(DocArtifact, page_params["base"])
            doc = next((d for d in docs if base and d.id == base.doc_id), None) or \
                db.query(Document).filter(Document.id == (base.doc_id if base else ""), readable_by(owner)).first()
        else:
            best = library_search.search(docs, routing.search_text_for_visual(turn.search), top_k=3)
            doc = next((d for d in docs if best and d.id == best[0]["doc_id"]), docs[0])
        if doc is None:
            return respond("The page to change isn't available any more. Ask for a new one.", "library")
        return _artifact_reply(db, doc, page_params, image_ask, req.query, owner, session_id, trace,
                               ip=request.client.host if request.client else None)
    # Deep research: a plan, then the library (+ web, + connected apps), then a cited report, all shown live.
    if not editing and features.enabled("research") and research.wants_research(req.query):
        return _research_reply(library_docs(), req.query, owner, session_id, trace, web=req.web is not False, apps=bool(req.notion))
    # "Pull vendor, amount and due date from these invoices": one cited row per document, filled in live.
    if not editing and features.enabled("extraction") and extraction.wants_extraction(req.query):
        docs = library_docs()
        if not docs:
            return respond("Add documents to your library first: the table gets one row per document.", "library")
        return _extraction_reply(docs, req.query, session_id, trace)
    if editing or routing.decide(req.query, turn, False).intent == "visual":
        turn.visual = True
        turn.search = routing.search_text_for_visual(turn.search)
        top_k = max(top_k, VISUAL_TOP_K)

    question, search = turn.question, turn.search
    # A chat with no document chosen: a question aimed at a connected app goes straight to the apps (no document
    # search, no "not in your documents" line first); otherwise the library is searched. A weak match is read by the
    # answer model too, quietly: if it finds nothing there, the apps and then the web take over as if it hadn't been
    # asked. (The reranker's score alone used to decide, and it hid most answers to broad questions; see
    # library_search.search.) Questions that collect dates find their passages by the dates in them.
    open_chat = not chosen
    to_apps = open_chat and bool(apps) and apps_search.mentions_app(question)
    chunks: list[dict] = []
    weak = dated = False
    if not to_apps:
        found = library_search.gather(library_docs(), search, top_k=top_k)
        chunks, dated, weak = found.chunks, found.dated, open_chat and found.weak
        if weak and turn.visual and not dated:
            chunks = []                                       # nothing to draw from
    if date_passages.personal(question) or date_passages.personal(search):
        req.web = False                                       # "my deadlines" aren't on the web; someone else's are
    sources = [
        {"chunk_id": c["chunk_id"], "page": c["page"], "doc_id": c["doc_id"], "filename": c["doc_name"],
         "score": round(c.get("rerank_score", c.get("rrf_score", 0)), 4), "rrf_score": round(c.get("rrf_score", 0), 4),
         "rerank_score": round(c.get("rerank_score", 0), 4), "text": c["chunk"][:300], **passage_flags(c["chunk"])}
        for c in chunks
    ]

    def generate():
        answered = bool(chunks)
        if chunks and turn.visual and features.enabled("visual_answers"):
            from services.injection import guard_output

            # a diagram (or table, chart …) from the pooled passages; an edit re-cites from this search's passages
            v = visual.build(req.query if editing else question, chunks, previous=editing["visual"] if editing else None,
                             recite=bool(editing))
            report = guard_output(v["markdown"], chunks) if v else None
            if v and not report.get("leaked"):
                payload = {k: v[k] for k in v if k != "markdown"}
                yield f"\n⟦visual {_dumps(payload)}⟧\n"
                yield report["text"]
                mid = _save_assistant_message(session_id, report["text"], sources, mode="library", trace_id=trace.trace_id,
                                              visual=_dumps(payload))
                yield f"\n⟦trace {_dumps({**trace.finish(output=report['text']), 'message_id': mid})}⟧\n"
                yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(sources)}"
                return
        if chunks:
            asked = question
            if about.docs:                                    # only the answer step: a web lookup never sees file names
                asked += "\n(They mean the document " + " and ".join(f"“{d.filename}”" for d in about.docs[:3]) + ".)"
            if dated:
                asked += date_passages.note(search)
            messages, fence = build_messages(asked, chunks, response_mode, turn=turn)
            guarded = GuardedStream(stream_response(messages, temperature), chunks, fence)
            held = ""                                         # nothing shows until it's clearly an answer (below)
            try:
                for piece in guarded:
                    if held is None:
                        yield piece
                        continue
                    held += piece
                    # a weak match is held until it's clearly an answer; a strong one only while it could be a refusal
                    if (len(held) > HOLD and not web_lookup.found_nothing(question, held)) if weak else not _may_refuse(held):
                        yield held
                        held = None
                final = guarded.report["text"]
                if held is not None:
                    looked = _second_look(question, final, chunks, response_mode, turn)
                    if looked:
                        final = held = looked
                    answered = bool(looked) or not web_lookup.found_nothing(question, final)
                    if answered:
                        yield held
                    elif not weak:
                        final = LIBRARY_EMPTY             # shown once, below, as before
            except AllProvidersFailed as e:
                logger.error("answer failed: %s", e)
                final = UNAVAILABLE
                yield f"{held or ''}\n{UNAVAILABLE}"
            if answered and guarded.report and guarded.needs_notice:
                yield f"\n⟦guard {_dumps(guarded.notice())}⟧\n"
        if answered:
            pass
        elif open_chat and about_documind.mentions_maker(question):
            # "Who is Chandan?" with nothing on it in their documents: it's about DocuMind's maker
            final = _about_reply(question, turn)
            yield final
            mid = _save_assistant_message(session_id, final, [], mode="about", trace_id=trace.trace_id)
            yield f"\n⟦trace {_dumps({**trace.finish(output=final), 'message_id': mid})}⟧\n"
            yield f"\n__SESSION_ID__{session_id}__SOURCES__[]"
            return
        elif open_chat:
            # nothing relevant in the library (or the question is for an app): straight to the apps, then the web,
            # with no "not in your documents" line first; that line shows only if they find nothing either
            added, web_payload = yield from _web_part(req, turn, question, LIBRARY_EMPTY, None, [], owner=owner, alone=True)
            final = "" if added else (LIBRARY_NOWHERE if apps else LIBRARY_EMPTY)
            if not added:
                yield final
            mid = _save_assistant_message(session_id, (final + added).lstrip(), [], mode="library", trace_id=trace.trace_id,
                                          web_json=_dumps(web_payload) if web_payload else None)
            yield f"\n⟦trace {_dumps({**trace.finish(output=final or added), 'message_id': mid})}⟧\n"
            yield f"\n__SESSION_ID__{session_id}__SOURCES__[]"
            return
        else:
            final = LIBRARY_EMPTY
            yield final
        added, web_payload = yield from _web_part(req, turn, question, final, None, chunks, owner=owner)
        mid = _save_assistant_message(session_id, final + added, sources, mode="library", trace_id=trace.trace_id,
                                      web_json=_dumps(web_payload) if web_payload else None)
        yield f"\n⟦trace {_dumps({**trace.finish(output=final), 'message_id': mid})}⟧\n"
        yield f"\n__SESSION_ID__{session_id}__SOURCES__{_dumps(sources)}"

    return StreamingResponse(tracing.iterate_with_trace(trace, generate()), media_type="text/plain")

