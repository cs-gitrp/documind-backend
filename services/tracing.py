"""
tracing.py — per-request tracing: local timings for the UI, Langfuse when configured.

Every chat request gets a RequestTrace. Retrieval stages, agent steps and LLM
calls record into it, which gives the chat UI a small performance line
(retrieval / LLM time, tokens, calls) with no external service at all.

If LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set, the same events are also
sent to Langfuse as one trace per request: a root observation with nested
retriever / agent-step / generation observations, user and session attached.
Langfuse Cloud's Hobby plan is free with no card; self-hosting also works
(set LANGFUSE_BASE_URL).

Why explicit parents instead of context managers: chat answers stream from a
generator that Starlette advances in a fresh context copy on every step, so
context-bound spans would come apart across yields. Each RequestTrace keeps
its own parent stack, and `iterate_with_trace` re-binds it before every step.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
import uuid
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

logger = logging.getLogger(__name__)

_current: ContextVar[RequestTrace | None] = ContextVar("documind_trace", default=None)
_client = None
_client_checked = False


def langfuse_client():
    """The Langfuse client, or None when keys aren't configured (tracing then stays local)."""
    global _client, _client_checked
    if _client_checked:
        return _client
    _client_checked = True
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse import Langfuse

        _client = Langfuse()  # reads LANGFUSE_* env vars
        logger.info("Langfuse tracing enabled")
    except Exception as e:  # noqa: BLE001 — tracing must never break the app
        logger.warning("Langfuse disabled: %s", e)
        _client = None
    return _client


def anonymous_user(client_id: str | None) -> str | None:
    """Stable pseudonym for the browser's client id; the raw id never leaves the server."""
    return hashlib.sha256(client_id.encode()).hexdigest()[:12] if client_id else None


class RequestTrace:
    def __init__(self, name: str, *, user_id: str | None = None, session_id: str | None = None,
                 input: Any = None, metadata: dict | None = None) -> None:
        self.name = name
        self.t0 = time.perf_counter()
        self.run_id = uuid.uuid4().hex               # joins one question's model calls in Distill
        self.distill: dict[str, str] = {}            # what Distill may keep of them (services/distill.py)
        self.stage_ms: dict[str, float] = defaultdict(float)
        self.llm_calls: list[dict] = []
        self._stack: list[Any] = []
        self.scores: dict[str, float] = {}
        self.root = None
        lf = langfuse_client()
        if lf is not None:
            try:
                from langfuse import propagate_attributes

                with propagate_attributes(user_id=user_id, session_id=session_id, trace_name=name, tags=["documind"]):
                    self.root = lf.start_observation(name=name, as_type="chain", input=input, metadata=metadata)
                self._stack.append(self.root)
            except Exception as e:  # noqa: BLE001
                logger.warning("Langfuse trace start failed: %s", e)

    def annotate(self, metadata: dict) -> None:
        """Attach decisions made after the trace started (e.g. the C2 route) to the trace in Langfuse."""
        if self.root is not None:
            try:
                self.root.update(metadata=metadata)
            except Exception as e:  # noqa: BLE001
                logger.debug("Langfuse annotate failed: %s", e)

    # ── recording ──
    def _parent(self):
        return self._stack[-1] if self._stack else None

    @contextmanager
    def span(self, name: str, as_type: str = "span", input: Any = None, stage: str | None = None):
        """Time a block; nest it under the current observation in Langfuse."""
        obs = None
        parent = self._parent()
        if parent is not None:
            try:
                obs = parent.start_observation(name=name, as_type=as_type, input=input)
                self._stack.append(obs)
            except Exception:  # noqa: BLE001
                obs = None
        t = time.perf_counter()
        holder: dict[str, Any] = {}
        try:
            yield holder
        finally:
            ms = (time.perf_counter() - t) * 1000
            self.stage_ms[stage or name] += ms
            if obs is not None:
                try:
                    obs.update(output=holder.get("output"), metadata={**holder.get("metadata", {}), "ms": round(ms, 1)})
                    obs.end()
                finally:
                    self._stack.pop()

    def generation(self, *, role: str, provider: str, model: str, messages: list[dict], output: str,
                   usage: dict | None, ms: float, ttft_ms: float | None = None, params: dict | None = None) -> None:
        self.stage_ms["llm"] += ms
        self.llm_calls.append({"role": role, "provider": provider, "model": model, "ms": round(ms),
                               "input_tokens": (usage or {}).get("input", 0), "output_tokens": (usage or {}).get("output", 0)})
        parent = self._parent()
        if parent is None:
            return
        try:
            gen = parent.start_observation(
                name=f"llm.{role}", as_type="generation", model=f"{provider}/{model}", input=messages,
                model_parameters={k: v for k, v in (params or {}).items() if isinstance(v, (str, int, float, bool))},
                usage_details={k: int(v) for k, v in (usage or {}).items() if v is not None},
            )
            gen.update(output=output, metadata={"ms": round(ms, 1), "ttft_ms": round(ttft_ms, 1) if ttft_ms else None})
            gen.end()
        except Exception as e:  # noqa: BLE001
            logger.debug("Langfuse generation failed: %s", e)

    @property
    def trace_id(self) -> str | None:
        return getattr(self.root, "trace_id", None) if self.root is not None else None

    # ── quality signals (Langfuse scores, filterable and chartable per trace) ──
    def score(self, name: str, value: float, comment: str | None = None) -> None:
        self.scores[name] = value
        if self.root is None:
            return
        try:
            self.root.score_trace(name=name, value=float(value), data_type="NUMERIC", comment=comment)
        except Exception as e:  # noqa: BLE001
            logger.debug("Langfuse score failed: %s", e)

    def score_claims(self, claims: list[dict] | None) -> None:
        """Self-check result as groundedness: supported = 1, partial = 0.5, over factual claims."""
        if not claims:
            return
        factual = [c for c in claims if c.get("supported") != "n/a"]
        if not factual:
            return
        weight = {"yes": 1.0, "partial": 0.5}
        g = sum(weight.get(c.get("supported"), 0.0) for c in factual) / len(factual)
        unsupported = sum(c.get("supported") == "no" for c in factual)
        self.score("groundedness", round(g, 3), f"{len(factual)} factual claims, {unsupported} unsupported")

    def score_guard(self, notice: dict) -> None:
        """What the prompt-injection guard saw, so attacks show up in dashboards."""
        self.score("injection_flagged_passages", len(notice.get("flagged") or []))
        self.score("injection_blocked", int(bool(notice.get("leaked") or notice.get("blocked_urls") or notice.get("images_removed"))),
                   ", ".join(f"{k}={v}" for k, v in notice.items() if v) or None)

    # ── results ──
    def summary(self) -> dict:
        tokens_in = sum(c["input_tokens"] for c in self.llm_calls)
        tokens_out = sum(c["output_tokens"] for c in self.llm_calls)
        return {
            "total_ms": round((time.perf_counter() - self.t0) * 1000),
            "retrieval_ms": round(self.stage_ms.get("retrieval", 0)),
            "llm_ms": round(self.stage_ms.get("llm", 0)),
            "llm_calls": len(self.llm_calls),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "models": sorted({f"{c['provider']}:{c['model']}" for c in self.llm_calls}),
            "traced": self.root is not None,
        }

    def finish(self, output: Any = None) -> dict:
        s = self.summary()
        if self.root is not None:
            try:
                self.root.update(output=output, metadata=s)
                self.root.end()
            except Exception as e:  # noqa: BLE001
                logger.debug("Langfuse finish failed: %s", e)
        return s


def current() -> RequestTrace | None:
    return _current.get()


def bind(trace: RequestTrace | None) -> None:
    _current.set(trace)


@contextmanager
def span(name: str, as_type: str = "span", input: Any = None, stage: str | None = None):
    """Span on the current request trace, or a no-op outside a request."""
    trace = _current.get()
    if trace is None:
        yield {}
        return
    with trace.span(name, as_type=as_type, input=input, stage=stage) as holder:
        yield holder


def iterate_with_trace(trace: RequestTrace, gen: Iterator) -> Iterator:
    """Advance `gen` with `trace` bound on every step (streaming runs each step in a fresh context)."""
    while True:
        bind(trace)
        try:
            item = next(gen)
        except StopIteration:
            return
        yield item


def shutdown() -> None:
    """Flush buffered events (call on app shutdown)."""
    if _client is not None:
        try:
            _client.flush()
        except Exception:  # noqa: BLE001
            pass
