"""R5: per-minute limits with Retry-After, and circuit breakers on the LLM router and web search providers."""

import io
import uuid

import httpx
import openai
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from main import app
from models.database import init_db
from services import limits

init_db()


# ── Per-minute token buckets ──

def test_a_bucket_allows_a_burst_then_one_per_interval():
    b = limits.TokenBucket(6, now=0.0)
    assert [b.take(0.0) for _ in range(6)] == [0.0] * 6
    assert b.take(0.0) == pytest.approx(10.0)            # 6 a minute: next token in 10 s
    assert b.take(9.0) == pytest.approx(1.0)
    assert b.take(10.0) == 0.0
    assert b.take(100.0) == 0.0 and b.tokens <= 6        # never stores more than the burst


def test_a_refusal_takes_nothing_from_the_other_bucket(monkeypatch):
    monkeypatch.setenv("BURST_ANSWER_PER_CLIENT", "100")
    monkeypatch.setenv("BURST_ANSWER_PER_IP", "1")
    ip, a, b = f"ip-{uuid.uuid4()}", f"a-{uuid.uuid4()}", f"b-{uuid.uuid4()}"
    limits._check_burst("answer", [("client", a), ("ip", ip)], now=0.0)
    with pytest.raises(HTTPException) as e:
        limits._check_burst("answer", [("client", b), ("ip", ip)], now=1.0)
    assert e.value.status_code == 429 and e.value.headers["Retry-After"] == "59"
    assert "Too many questions in a minute" in e.value.detail
    assert limits._buckets[f"answer:client:{b}"].tokens == pytest.approx(100)   # given back


@pytest.fixture
def limits_on(monkeypatch):
    monkeypatch.setenv("LIMITS_ENABLED", "1")


def test_bursting_uploads_get_429_with_retry_after(limits_on, monkeypatch):
    monkeypatch.setenv("BURST_UPLOAD_PER_CLIENT", "2")
    monkeypatch.setattr("routers.documents.queue.enqueue", lambda *a, **k: "job")       # no indexing needed
    c = TestClient(app)
    h = {"X-Client-Id": f"burst-{uuid.uuid4()}"}
    codes = [c.post("/api/documents/upload", files={"file": (f"{i}.txt", io.BytesIO(b"hello"))}, headers=h)
             for i in range(3)]
    assert [r.status_code for r in codes] == [200, 200, 429]
    assert 1 <= int(codes[2].headers["retry-after"]) <= 30
    assert "Too many uploads in a minute" in codes[2].json()["detail"]


def test_the_daily_cap_says_when_it_resets(limits_on, monkeypatch):
    monkeypatch.setenv("LIMIT_ANSWER_PER_CLIENT", "1")
    cid = f"d-{uuid.uuid4()}"
    limits.check_and_count("answer", cid, None)
    with pytest.raises(HTTPException) as e:
        limits.check_and_count("answer", cid, None)
    assert e.value.status_code == 429 and 0 < int(e.value.headers["Retry-After"]) <= 86400


# ── LLM router circuit breaker ──

def _err(kind, msg="boom"):
    req = httpx.Request("POST", "https://llm.example/v1/chat/completions")
    if kind == "rate":
        return openai.RateLimitError(msg, response=httpx.Response(429, request=req), body=None)
    if kind == "auth":
        return openai.AuthenticationError(msg, response=httpx.Response(401, request=req), body=None)
    return openai.InternalServerError(msg, response=httpx.Response(500, request=req), body=None)


@pytest.fixture
def router(monkeypatch):
    import services.llm_router as r

    calls, behaviour = [], {}

    class Completions:
        def __init__(self, model_box):
            self.box = model_box

        def create(self, model, **k):
            calls.append(model)
            outcome = behaviour.get(model)
            if outcome:
                raise outcome
            return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": f"from {model}"})()})()],
                                  "usage": None})()

    fake = type("Client", (), {"chat": type("Chat", (), {"completions": Completions(None)})()})()
    monkeypatch.setattr(r, "_client", lambda provider, retries: fake)
    monkeypatch.setattr(r, "candidates", lambda role: [r.Candidate("groq", "A"), r.Candidate("groq", "B")])
    monkeypatch.setattr(r, "_record", lambda *a, **k: None)
    r._cooldown.clear()
    r._failures.clear()
    clock = [1000.0]
    monkeypatch.setattr(r.time, "monotonic", lambda: clock[0])
    yield r, calls, behaviour, clock
    r._cooldown.clear()
    r._failures.clear()


def test_a_rate_limited_model_is_skipped_until_it_frees_up(router):
    r, calls, behaviour, clock = router
    behaviour["A"] = _err("rate", "Rate limit reached. Please try again in 1m30s.")
    assert r.complete("answer", [])[0] == "from B"
    behaviour.pop("A")
    calls.clear()
    assert r.complete("answer", [])[0] == "from B" and calls == ["B"]          # A not even tried
    assert r.breaker_state() == {"groq:A": 90}
    clock[0] += 91
    calls.clear()
    assert r.complete("answer", [])[0] == "from A" and calls == ["A"]          # recovered
    assert r.breaker_state() == {}


def test_repeated_server_errors_trip_the_breaker_but_auth_errors_do_not(router):
    r, calls, behaviour, clock = router
    behaviour["A"] = _err("5xx")
    for _ in range(r.FAIL_THRESHOLD):
        assert r.complete("answer", [])[0] == "from B"
    assert "groq:A" in r.breaker_state()
    r._cooldown.clear()
    r._failures.clear()
    behaviour["A"] = _err("auth")
    for _ in range(5):
        r.complete("answer", [])
    assert r.breaker_state() == {}                     # a config problem, not an outage: always reported


def test_when_everything_is_cooling_the_soonest_is_still_tried(router):
    r, calls, behaviour, clock = router
    behaviour["A"] = _err("rate", "try again in 5m0s")
    behaviour["B"] = _err("rate", "try again in 20s")
    with pytest.raises(r.AllProvidersFailed) as e:
        r.complete("answer", [])
    assert e.value.retry_after_s == 20
    behaviour.clear()
    calls.clear()
    assert r.complete("answer", [])[0] == "from B" and calls == ["B"]          # not refused outright


# ── Web search circuit breaker ──

def test_a_failed_web_provider_is_skipped_but_its_cache_still_serves(monkeypatch):
    from services import web_lookup as W

    hits = []

    def flaky(q):
        hits.append(q)
        if q.startswith("down"):
            raise httpx.HTTPStatusError("429", request=httpx.Request("POST", "https://x"),
                                        response=httpx.Response(429, request=httpx.Request("POST", "https://x")))
        return [W.WebPage("T", "https://example.org", "example.org", "text", "exa")]
    monkeypatch.setitem(W.PROVIDERS, "exa", flaky)
    W._down_until.pop("exa", None)
    cached_q = f"cached {uuid.uuid4()}"
    assert W._try("exa", cached_q)                       # live, then cached
    assert W._try("exa", f"down {uuid.uuid4()}") is None
    assert W._down_until["exa"] > 0
    n = len(hits)
    assert W._try("exa", f"fresh {uuid.uuid4()}") is None and len(hits) == n     # skipped: no live call
    assert W._try("exa", cached_q)                       # cache still answers while the provider cools
    W._down_until.pop("exa", None)


# ── Load-test provider ──

def test_the_fake_provider_is_off_unless_explicitly_enabled(monkeypatch):
    import services.llm_router as r

    monkeypatch.setenv("LLM_PROVIDERS", "fake,groq")
    monkeypatch.delenv("FAKE_LLM", raising=False)
    assert "fake" not in r.enabled_providers()
    monkeypatch.setenv("FAKE_LLM", "1")
    monkeypatch.setenv("FAKE_LLM_TTFT_MS", "0")
    monkeypatch.setenv("FAKE_LLM_TOKEN_MS", "0")
    assert r.enabled_providers()[0] == "fake"
    assert "".join(r.stream_text("answer", [{"role": "user", "content": "q"}])) == r.FAKE_ANSWER
    assert r.complete("answer", [{"role": "user", "content": "q"}])[0] == r.FAKE_ANSWER
