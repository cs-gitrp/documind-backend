"""
agent.py — DocuMind v2  (Agentic Tool-Calling Loop)

Turns DocuMind from "query → retrieve → answer" into a true agent:

  Tools exposed to the LLM:
  ┌─────────────────────────┬────────────────────────────────────────────────────┐
  │ search_document         │ Retrieve passages from the current document        │
  │ search_all_documents    │ Retrieve passages across ALL uploaded documents     │
  │ calculate               │ Evaluate a math expression (AST-checked, no eval)  │
  │ extract_metadata        │ Return doc stats (pages, chunk count)              │
  │ summarize_section       │ Summarise a specific page range                    │
  └─────────────────────────┴────────────────────────────────────────────────────┘

The loop:
  1. User message + tool definitions → Groq (streaming)
  2. If tool_calls in response → execute tool(s) → append results → repeat
  3. When no more tool calls → the answer has already streamed token by token

We use Groq's native tool-calling API (OpenAI-compatible format).
"""

import json
import logging
import os
from collections.abc import Generator
from typing import Any

from config import INDEX_DIR
from services.calculator import safe_calculate
from services.groq_client import client
from services.query_rewriter import rewrite_and_expand
from services.retrieval import retrieve_hybrid

logger = logging.getLogger(__name__)

# Both must support tool calling on Groq. Override with env vars.
_AGENT_MODEL = os.getenv("AGENT_MODEL", "openai/gpt-oss-20b")
_FALLBACK_MODEL = os.getenv("AGENT_FALLBACK_MODEL", "openai/gpt-oss-120b")

# ─────────────────────────────────────────────
#  Tool definitions (Groq / OpenAI format)
# ─────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": (
                "Search within a specific document for passages relevant to a query. "
                "Always call this before attempting to answer factual questions about the document."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "The document ID to search in.",
                    },
                    "query": {
                        "type": "string",
                        "description": "The search query — be specific.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of passages to retrieve (default 5).",
                        "default": 5,
                    },
                },
                "required": ["doc_id", "query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_all_documents",
            "description": (
                "Search across ALL indexed documents. Use when the user asks a cross-document question "
                "or when you don't know which document contains the answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query.",
                    },
                    "top_k_per_doc": {
                        "type": "integer",
                        "description": "Results per document (default 3).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a math expression (numbers, + - * / // % **, math functions). "
                "Use for arithmetic, percentages, conversions found in the document. "
                "Example: '(42 * 1.18)' or 'math.log(1000, 10)'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "A safe Python math expression.",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_metadata",
            "description": "Get metadata about a document: page count, chunk count, file name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "The document ID.",
                    },
                },
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_section",
            "description": "Return all chunks from a specific page range of a document.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id":     {"type": "string"},
                    "page_start": {"type": "integer", "description": "First page (1-indexed)"},
                    "page_end":   {"type": "integer", "description": "Last page (inclusive)"},
                },
                "required": ["doc_id", "page_start", "page_end"],
            },
        },
    },
]

# ─────────────────────────────────────────────
#  Tool execution
#  Each tool returns a dict. _execute_tool serialises it for the LLM and the
#  agent loop reads the "passages" from search tools to build the sources list.
# ─────────────────────────────────────────────

def _score(r: dict) -> float:
    return float(r.get("rerank_score", r.get("rrf_score", r.get("score", 0))))

def _passage(doc_id: str, r: dict, text_limit: int) -> dict:
    return {
        "doc_id":       doc_id,
        "chunk_id":     int(r["chunk_id"]),
        "page":         int(r["page"]),
        "score":        round(_score(r), 4),
        "rrf_score":    round(float(r.get("rrf_score", 0)), 4),
        "rerank_score": round(float(r.get("rerank_score", 0)), 4),
        "text":         r["chunk"][:text_limit],
    }

def _tool_search_document(doc_id: str, query: str, top_k: int = 5) -> dict:
    """Run hybrid retrieval with HyDE query rewriting."""
    rewritten = rewrite_and_expand(query, use_hyde=True, use_multi=False)
    results   = retrieve_hybrid(doc_id, rewritten["hyde_query"], top_k=top_k)
    if not results:
        return {"error": "No passages found."}
    return {
        "doc_id":   doc_id,
        "query":    query,
        "passages": [_passage(doc_id, r, 800) for r in results],
    }

def _tool_search_all_documents(query: str, top_k_per_doc: int = 3) -> dict:
    """Search across all indexed documents."""
    meta_files = [f for f in os.listdir(INDEX_DIR) if f.endswith("_meta.json")]
    passages: list[dict] = []
    for meta_file in meta_files:
        doc_id = meta_file.replace("_meta.json", "")
        try:
            for r in retrieve_hybrid(doc_id, query, top_k=top_k_per_doc):
                passages.append(_passage(doc_id, r, 500))
        except Exception as e:
            logger.warning("Search failed for doc %s: %s", doc_id, e)

    passages.sort(key=lambda x: -x["score"])
    return {"query": query, "passages": passages[:top_k_per_doc * 3]}

def _tool_calculate(expression: str) -> dict:
    try:
        return {"expression": expression, "result": safe_calculate(expression)}
    except (ValueError, SyntaxError, TypeError, ZeroDivisionError, OverflowError) as e:
        return {"error": str(e)}

def _load_meta(doc_id: str) -> dict | None:
    meta_path = os.path.join(INDEX_DIR, f"{doc_id}_meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)

def _tool_extract_metadata(doc_id: str) -> dict:
    meta = _load_meta(doc_id)
    if meta is None:
        return {"error": f"Document {doc_id} not found."}
    pages = meta.get("pages", [])
    return {
        "doc_id":      doc_id,
        "chunk_count": len(meta.get("chunks", [])),
        "page_count":  max(pages) if pages else 0,
    }

def _tool_summarize_section(doc_id: str, page_start: int, page_end: int) -> dict:
    meta = _load_meta(doc_id)
    if meta is None:
        return {"error": f"Document {doc_id} not found."}
    chunks = meta.get("chunks", [])
    pages  = meta.get("pages", [1] * len(chunks))
    section_chunks = [chunks[i] for i, p in enumerate(pages) if page_start <= p <= page_end]
    return {
        "page_range":  f"{page_start}-{page_end}",
        "chunk_count": len(section_chunks),
        "text":        "\n\n".join(section_chunks[:10]),  # cap at 10 chunks
    }

TOOL_REGISTRY = {
    "search_document":      _tool_search_document,
    "search_all_documents": _tool_search_all_documents,
    "calculate":            _tool_calculate,
    "extract_metadata":     _tool_extract_metadata,
    "summarize_section":    _tool_summarize_section,
}

def _execute_tool(name: str, args: dict) -> dict:
    fn = TOOL_REGISTRY.get(name)
    if not fn:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(**args)
    except Exception as e:
        logger.error("Tool %s failed: %s", name, e)
        return {"error": str(e)}

# ─────────────────────────────────────────────
#  Agent loop
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are DocuMind, an intelligent document analysis assistant.

Rules:
1. Call search_document ONCE per question — do not repeat the same search.
2. After receiving tool results, IMMEDIATELY write your final answer. Do not search again unless the results were completely empty.
3. Cite page numbers from retrieved passages in your answer.
4. If a question cannot be answered from the document, say so clearly after ONE search attempt.
5. Keep answers concise and factual."""

# Events yielded by run_agent:
#   {"type": "token",   "text": str}         — part of the final answer, stream as-is
#   {"type": "tool",    "names": list[str]}  — tools called this turn (UI status only)
#   {"type": "sources", "sources": list}     — passages the search tools returned, once at the end
#   {"type": "error",   "text": str}         — the agent could not finish
AgentEvent = dict[str, Any]

def _open_stream(messages: list[dict], tool_choice: str, temperature: float):
    """Start a streaming completion, falling back to a second model if the first errors."""
    last_err: Exception | None = None
    for model in dict.fromkeys([_AGENT_MODEL, _FALLBACK_MODEL]):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice=tool_choice,
                temperature=temperature,
                max_tokens=2048,
                stream=True,
            )
        except Exception as e:  # noqa: BLE001 — SDK already retried 429/5xx
            logger.warning("Agent model %s failed: %s", model, e)
            last_err = e
    raise RuntimeError(f"All agent models failed: {last_err}")

def run_agent(
    query:       str,
    doc_id:      str,
    history:     list[dict[str, Any]] | None = None,
    max_turns:   int = 6,
    temperature: float = 0.3,
) -> Generator[AgentEvent, None, None]:
    """
    Agentic loop with real token streaming.
    Every turn streams; content deltas go straight to the caller, tool-call deltas
    are accumulated and executed. Stops on a turn with no tool calls.
    """
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": f"[Document ID: {doc_id}]\n\nUser question: {query}"})

    sources: dict[tuple[str, int], dict] = {}
    answered = False
    failed = False

    for turn in range(max_turns):
        # Force a final answer after turn 3 to prevent endless tool loops.
        tool_choice = "none" if turn >= 3 else "auto"
        try:
            stream = _open_stream(messages, tool_choice, temperature)
        except RuntimeError as e:
            logger.error("Agent LLM call failed: %s", e)
            yield {"type": "error", "text": "The language model is unavailable right now. Please try again."}
            failed = True
            break

        content_parts: list[str] = []
        calls: dict[int, dict] = {}   # index → {"id", "name", "arguments"}
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content_parts.append(delta.content)
                    yield {"type": "token", "text": delta.content}
                for tc in delta.tool_calls or []:
                    slot = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function and tc.function.name:
                        slot["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["arguments"] += tc.function.arguments
        except Exception as e:  # noqa: BLE001
            logger.error("Agent stream broke: %s", e)
            yield {"type": "error", "text": "The answer was cut off by a model error."}
            failed = True
            break

        if not calls:
            answered = bool("".join(content_parts).strip())
            break

        # ── Tool-call turn: record the call, run each tool, feed results back ──
        ordered = [calls[i] for i in sorted(calls)]
        messages.append({
            "role":    "assistant",
            "content": "".join(content_parts),
            "tool_calls": [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in ordered
            ],
        })
        for c in ordered:
            try:
                args = json.loads(c["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            logger.info("Agent calling tool: %s(%s)", c["name"], list(args))
            result = _execute_tool(c["name"], args)
            for p in result.get("passages", []):
                key = (p["doc_id"], p["chunk_id"])
                if key not in sources or p["score"] > sources[key]["score"]:
                    sources[key] = {**p, "text": p["text"][:300]}
            messages.append({
                "role":         "tool",
                "tool_call_id": c["id"],
                "name":         c["name"],
                "content":      json.dumps(result, ensure_ascii=False, default=str),
            })
        yield {"type": "tool", "names": [c["name"] for c in ordered]}

    if not answered and not failed:
        yield {"type": "token", "text": "I couldn't produce a final answer for this question."}

    yield {"type": "sources", "sources": sorted(sources.values(), key=lambda s: -s["score"])}
