"""
llm_router.py — provider-agnostic LLM access with free-tier fallback.

Every provider here exposes an OpenAI-compatible Chat Completions API, so one
SDK covers them all. Each *role* (what the call is for) has an ordered list of
(provider, model) candidates. A call tries them in order and moves on when a
provider is rate-limited, unreachable, misconfigured or errors before the first
token. Only providers whose API key is set are used, so Groq alone works exactly
as before; adding GEMINI_API_KEY or OPENROUTER_API_KEY just adds fallbacks.

All three providers have no-card free tiers. Note: Gemini's free tier may use
prompts to improve Google products, so keep it for demo/public documents.

Environment:
  LLM_PROVIDERS            order to try, default "groq,gemini,openrouter"
  GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY
  <PROVIDER>_MODEL         override the model for every role, e.g. GEMINI_MODEL
  <PROVIDER>_MODEL_<ROLE>  override one role, e.g. GROQ_MODEL_JUDGE
  LLM_MAX_RETRIES          SDK retries per candidate when it is the last resort (default 6)
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import httpx
import openai

logger = logging.getLogger(__name__)

ROLES = ("answer", "rewrite", "agent", "judge", "plan", "verify", "create", "vision")


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: str
    # Default models per role; a list means "try these in order on this provider".
    models: dict[str, list[str]]
    # Extra request fields this provider understands (e.g. reasoning effort).
    extra: dict[str, dict[str, Any]]


_GPT_OSS_SMALL = "openai/gpt-oss-20b"
_GPT_OSS_LARGE = "openai/gpt-oss-120b"
# Qwen 3.8 (27B) on Groq has its own daily cap, separate from gpt-oss: the last Groq model for every role, so a day the
# gpt-oss caps run out (evals, 8-9 Dec 2026) still answers on Groq before falling back to Gemini/OpenRouter.
_QWEN = "qwen/qwen3.8-27b"

PROVIDERS: dict[str, Provider] = {
    "groq": Provider(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        key_env="GROQ_API_KEY",
        models={
            "answer": [_GPT_OSS_SMALL, _GPT_OSS_LARGE, _QWEN],
            "rewrite": [_GPT_OSS_SMALL, _QWEN],
            "agent": [_GPT_OSS_SMALL, _GPT_OSS_LARGE, _QWEN],
            "judge": [_GPT_OSS_LARGE, _GPT_OSS_SMALL, _QWEN],
            "plan": [_GPT_OSS_SMALL, _QWEN],
            "verify": [_GPT_OSS_SMALL, _GPT_OSS_LARGE, _QWEN],
            # Visuals 2 generated pages: long, designed HTML; the large model writes markedly better pages
            "create": [_GPT_OSS_LARGE, _GPT_OSS_SMALL, _QWEN],
            # images as documents: describing a picture (Qwen 3.8 reads images; Llama 4 Scout was withdrawn 9 Dec 2026)
            "vision": [_QWEN],
        },
        # gpt-oss spends hidden reasoning tokens out of max_tokens; keep short tasks lean.
        extra={
            "rewrite": {"reasoning_effort": "low"},
            "answer": {"reasoning_effort": "low"},
            "agent": {"reasoning_effort": "low"},
            "judge": {"reasoning_effort": "medium"},
            "plan": {"reasoning_effort": "low"},
            "verify": {"reasoning_effort": "low"},
            "create": {"reasoning_effort": "low"},
        },
    ),
    "gemini": Provider(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_env="GEMINI_API_KEY",
        # Free tier (checked 3 Dec 2026): the lite models answer; full Flash models were returning
        # 503s/timeouts, and the 2.5 family is closed to new users. Google points to 3.5-flash-lite.
        models={role: ["gemini-3.5-flash-lite", "gemini-flash-lite-latest"] for role in ROLES},
        extra={},
    ),
    "openrouter": Provider(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        key_env="OPENROUTER_API_KEY",
        # The ":free" catalogue changes often (gpt-oss-20b:free was withdrawn); each entry is tried in
        # order, and OPENROUTER_MODEL / OPENROUTER_MODEL_<ROLE> override without a deploy.
        models={role: ["nvidia/nemotron-3.5-super-vl:free", "nvidia/nemotron-3.5-lightning:free", "google/gemma-4-31b-it:free"]
                for role in ROLES},
        # Nemotron reasons before answering; keep that short so it can't eat the whole token budget.
        extra={role: {"extra_body": {"reasoning": {"effort": "low"}}} for role in ROLES},
    ),
    # Distill (services/distill.py): Groq's models through our own gateway, which records the calls so DocuMind can train
    # smaller models. Used only when it's set up and listed in LLM_PROVIDERS, e.g. "distill,groq,gemini,openrouter"; if
    # it's down, the next provider answers as usual.
    "distill": Provider(name="distill", base_url="", key_env="DISTILL_API_KEY", models={}, extra={}),
    # Load tests only (evals/load): a canned answer streamed at a realistic pace, so a load test measures DocuMind
    # (retrieval, OCR, queue, streaming) and not a free provider's quota. Enabled only with FAKE_LLM=1 AND "fake"
    # listed in LLM_PROVIDERS; never in production.
    "fake": Provider(name="fake", base_url="", key_env="FAKE_LLM", models={role: ["canned"] for role in ROLES}, extra={}),
}

PROVIDERS["distill"] = replace(PROVIDERS["distill"], models=PROVIDERS["groq"].models, extra=PROVIDERS["groq"].extra)

FAKE_ANSWER = ("According to the document, the figure asked about is reported in the quarterly review [1]. "
               "It is described together with the main drivers of the result and the outlook for next quarter [1].")


def _fake(stream: bool) -> Any:
    from types import SimpleNamespace as NS

    ttft = float(_env("FAKE_LLM_TTFT_MS") or 300) / 1000
    per_token = float(_env("FAKE_LLM_TOKEN_MS") or 15) / 1000
    words = FAKE_ANSWER.split(" ")
    if not stream:
        time.sleep(ttft + per_token * len(words))
        return NS(choices=[NS(message=NS(content=FAKE_ANSWER))], usage=None)

    def chunks():
        time.sleep(ttft)
        for i, w in enumerate(words):
            yield NS(choices=[NS(delta=NS(content=(" " if i else "") + w))], usage=None)
            time.sleep(per_token)
    return chunks()


@dataclass(frozen=True)
class Candidate:
    provider: str
    model: str


class AllProvidersFailed(RuntimeError):
    """Every configured provider/model for a role failed."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        # Shortest "try again in …" any candidate asked for (when one of them frees up), if any.
        self.retry_after_s = retry_after_s


_RETRY_HINT = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", re.I)


def _retry_after(e: Exception) -> float | None:
    m = _RETRY_HINT.search(str(e))
    if not m or not any(m.groups()):
        return None
    h, mins, secs = (float(x) if x else 0.0 for x in m.groups())
    return h * 3600 + mins * 60 + secs


# R5 circuit breaker: a model that said "rate limited, try again in N s" (or kept failing) is skipped until then,
# so a question doesn't pay a round trip and a retry to a model that will refuse (Groq's daily cap lasted all
# afternoon on 5 Dec). When every candidate is cooling down, the one that frees up first is still tried.
_cooldown: dict[str, float] = {}             # "provider:model" -> monotonic time it may be tried again
_failures: Counter[str] = Counter()          # consecutive non-rate-limit failures
FAIL_THRESHOLD, FAIL_COOLDOWN_S, MAX_COOLDOWN_S = 3, 30.0, 3600.0


# With several replicas (REDIS_URL), cool-downs are shared through services/shared.py: the replica that hits a
# rate limit spares the others the round trip. Each process still keeps its own copy as the fallback.
def _cool(c: "Candidate", seconds: float) -> None:
    from services import shared

    seconds = min(seconds, MAX_COOLDOWN_S)
    with _lock:
        _cooldown[f"{c.provider}:{c.model}"] = time.monotonic() + seconds
    shared.cool(f"llm:{c.provider}:{c.model}", seconds)


def _healthy(c: "Candidate") -> None:
    from services import shared

    key = f"{c.provider}:{c.model}"
    with _lock:
        had = _cooldown.pop(key, None) is not None or _failures.pop(key, None) is not None
    if had:
        shared.clear(f"llm:{key}")


def _cooling_until(keys: list[str]) -> dict[str, float]:
    """key -> monotonic time it may be tried again: the later of this process's view and the shared one."""
    from services import shared

    now = time.monotonic()
    with _lock:
        out = {k: _cooldown.get(k, 0.0) for k in keys}
    for k, left in (shared.cooling([f"llm:{k}" for k in keys]) or {}).items():
        k = k.removeprefix("llm:")
        out[k] = max(out.get(k, 0.0), now + left)
    return out


def _order(cands: list["Candidate"]) -> list["Candidate"]:
    """Candidates not cooling down, in their order; if all are cooling, the soonest to recover first."""
    now = time.monotonic()
    until = _cooling_until([f"{c.provider}:{c.model}" for c in cands])
    ready = [c for c in cands if until[f"{c.provider}:{c.model}"] <= now]
    if ready:
        return ready
    return sorted(cands, key=lambda c: until[f"{c.provider}:{c.model}"])[:1]


def breaker_state() -> dict:
    now = time.monotonic()
    keys = {f"{c.provider}:{c.model}" for role in ROLES for c in candidates(role)} | set(_cooldown)
    until = _cooling_until(sorted(keys))
    return {k: round(t - now) for k, t in until.items() if t > now}


_clients: dict[tuple[str, int], openai.OpenAI] = {}
_lock = threading.Lock()
# How often each provider:model actually served a request (cheap telemetry).
usage: Counter[str] = Counter()


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def enabled_providers() -> list[str]:
    order = [p.strip() for p in (_env("LLM_PROVIDERS") or "groq,gemini,openrouter").split(",")]
    return [p for p in order if p in PROVIDERS and _env(PROVIDERS[p].key_env) and (p != "distill" or _env("DISTILL_BASE_URL"))]


def candidates(role: str) -> list[Candidate]:
    if role not in ROLES:
        raise ValueError(f"Unknown LLM role: {role}")
    out: list[Candidate] = []
    for name in enabled_providers():
        p = PROVIDERS[name]
        override = _env(f"{name.upper()}_MODEL_{role.upper()}") or _env(f"{name.upper()}_MODEL")
        models = [m.strip() for m in override.split(",")] if override else p.models[role]
        out.extend(Candidate(name, m) for m in models if m)
    return out


def _client(provider: str, retries: int) -> openai.OpenAI:
    key = (provider, retries)
    with _lock:
        if key not in _clients:
            p = PROVIDERS[provider]
            timeout = float(_env("LLM_TIMEOUT_S") or 60)
            _clients[key] = openai.OpenAI(
                api_key=_env(p.key_env),
                base_url=_env("DISTILL_BASE_URL") if provider == "distill" else p.base_url,
                max_retries=retries,
                # our own gateway answers a connection at once or is down: then the next provider shouldn't wait
                timeout=httpx.Timeout(timeout, connect=2.0) if provider == "distill" else timeout,
            )
        return _clients[key]


def _text(resp: Any) -> str:
    try:
        return (resp.choices[0].message.content or "").strip()
    except (AttributeError, IndexError, TypeError):
        return ""


def _create(role: str, messages: list[dict], stream: bool, **kwargs: Any) -> tuple[Any, Candidate]:
    cands = candidates(role)
    if not cands:
        raise AllProvidersFailed("No LLM provider is configured. Set GROQ_API_KEY (free, no card) in .env.")
    last_retries = int(_env("LLM_MAX_RETRIES") or 6)
    errors: list[str] = []
    retry_after: float | None = None
    cands = _order(cands)
    distill_down = False
    for i, c in enumerate(cands):
        is_last = i == len(cands) - 1
        if c.provider == "distill" and distill_down and not is_last:
            continue                             # one gateway serves all its models: don't knock again
        # Retry only when nothing else is left. Any retry here waits as long as a busy model asks (48 s on 11 Dec), while
        # the next model in line could answer at once.
        retries = last_retries if is_last else 0
        params = {**PROVIDERS[c.provider].extra.get(role, {}), **kwargs}
        if c.provider == "distill":
            from services import distill

            params["extra_headers"] = {**distill.headers(role), **(kwargs.get("extra_headers") or {})}
        try:
            if c.provider == "fake":
                resp = _fake(stream)
            else:
                resp = _client(c.provider, retries).chat.completions.create(
                    model=c.model, messages=messages, stream=stream, **params
                )
            if not stream and not is_last and not _text(resp):
                # A reasoning model can spend the whole budget thinking and return no text (Nemotron on OpenRouter,
                # long JSON tasks, 8 Dec 2026): that's no answer, so try the next model instead of returning "".
                logger.warning("LLM %s via %s:%s returned no text; trying the next model", role, c.provider, c.model)
                errors.append(f"{c.provider}:{c.model}: empty reply")
                continue
            usage[f"{c.provider}:{c.model}"] += 1
            _healthy(c)
            if i:
                logger.info("LLM %s served by fallback %s:%s", role, c.provider, c.model)
            return resp, c
        except openai.APIError as e:
            # Rate limit, auth, unknown model, 5xx, connection: all mean "try the next one".
            logger.warning("LLM %s via %s:%s failed: %s", role, c.provider, c.model, e)
            distill_down = distill_down or (c.provider == "distill" and isinstance(e, openai.APIConnectionError))
            errors.append(f"{c.provider}:{c.model}: {type(e).__name__}")
            hint = _retry_after(e)
            if isinstance(e, openai.RateLimitError):
                _cool(c, hint if hint is not None else FAIL_COOLDOWN_S)
            elif not isinstance(e, (openai.AuthenticationError, openai.NotFoundError, openai.BadRequestError)):
                from services import shared

                with _lock:
                    _failures[f"{c.provider}:{c.model}"] += 1
                    n = _failures[f"{c.provider}:{c.model}"]
                n = shared.count_failure(f"llm:{c.provider}:{c.model}") or n     # across replicas when shared
                if n >= FAIL_THRESHOLD:
                    _cool(c, FAIL_COOLDOWN_S)
            if hint is not None:
                # The soonest any candidate frees up: a 1 s per-minute limit on one model
                # shouldn't wait out another model's daily cap.
                retry_after = hint if retry_after is None else min(retry_after, hint)
    raise AllProvidersFailed("All LLM providers failed (" + "; ".join(errors) + ")", retry_after)


def _usage(obj: Any) -> dict | None:
    """OpenAI-format usage → {'input', 'output'} token counts (None if absent)."""
    u = getattr(obj, "usage", None)
    if u is None:
        return None
    return {"input": getattr(u, "prompt_tokens", 0) or 0, "output": getattr(u, "completion_tokens", 0) or 0}


def _record(role: str, served: Candidate, messages: list[dict], output: str, usage: dict | None,
            t0: float, ttft: float | None, params: dict) -> None:
    from services import quota, tracing

    if usage:  # daily free-tier budget (services/quota.py); metering never breaks a call
        provider = "groq" if served.provider == "distill" else served.provider     # Distill passes on to Groq
        quota.add(f"tokens:{provider}", usage.get("input", 0) + usage.get("output", 0))
    trace = tracing.current()
    if trace is not None:
        # a picture sent to a vision model stays out of traces: only its place is recorded
        messages = [{**m, "content": [p if p.get("type") != "image_url" else {"type": "image_url", "image_url": "[image]"}
                                      for p in m["content"]]} if isinstance(m.get("content"), list) else m for m in messages]
        trace.generation(role=role, provider=served.provider, model=served.model, messages=messages, output=output,
                         usage=usage, ms=(time.perf_counter() - t0) * 1000,
                         ttft_ms=(ttft - t0) * 1000 if ttft else None, params=params)


def complete(role: str, messages: list[dict], **kwargs: Any) -> tuple[str, Candidate]:
    """Non-streaming call. Returns (text, who served it). Text may be '' for reasoning models."""
    t0 = time.perf_counter()
    resp, served = _create(role, messages, stream=False, **kwargs)
    text = (resp.choices[0].message.content or "").strip()
    _record(role, served, messages, text, _usage(resp), t0, None, kwargs)
    return text, served


def _traced(chunks: Iterator[Any], role: str, served: Candidate, messages: list[dict], t0: float, params: dict) -> Iterator[Any]:
    """Pass chunks through while timing the stream and collecting text + usage for the trace."""
    parts: list[str] = []
    usage, ttft = None, None
    try:
        for chunk in chunks:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                ttft = ttft or time.perf_counter()
                parts.append(chunk.choices[0].delta.content)
            usage = _usage(chunk) or usage
            # Groq also reports usage under x_groq on the final chunk
            xg = getattr(chunk, "x_groq", None)
            if usage is None and isinstance(xg, dict) and xg.get("usage"):
                u = xg["usage"]
                usage = {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)}
            yield chunk
    finally:
        _record(role, served, messages, "".join(parts), usage, t0, ttft, params)


def stream(role: str, messages: list[dict], **kwargs: Any) -> tuple[Iterator[Any], Candidate]:
    """
    Streaming call. Failover happens only while opening the stream; once tokens
    flow, a mid-stream failure is the caller's to handle (text was already shown).
    Token usage is requested in the final chunk so traces can count it.
    """
    t0 = time.perf_counter()
    kwargs.setdefault("stream_options", {"include_usage": True})
    resp, served = _create(role, messages, stream=True, **kwargs)
    return _traced(iter(resp), role, served, messages, t0, kwargs), served


def stream_text(role: str, messages: list[dict], **kwargs: Any) -> Iterator[str]:
    """Convenience: yield only content deltas."""
    chunks, _ = stream(role, messages, **kwargs)
    for chunk in chunks:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
