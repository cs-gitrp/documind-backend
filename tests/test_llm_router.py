"""Provider router: candidate ordering, env overrides and failover. No network."""

from types import SimpleNamespace as NS

import httpx
import openai
import pytest

import services.llm_router as router


@pytest.fixture
def env(monkeypatch):
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "LLM_PROVIDERS",
                "GROQ_MODEL", "GROQ_MODEL_JUDGE", "GEMINI_MODEL"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def _rate_limited():
    req = httpx.Request("POST", "https://example.test")
    return openai.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)


class FakeClient:
    def __init__(self, name, log, fail=False):
        self.name, self.log, self.fail = name, log, fail
        self.chat = NS(completions=NS(create=self.create))

    def create(self, model, messages, stream, **kw):
        self.log.append((self.name, model, kw))
        if self.fail:
            raise _rate_limited()
        msg = NS(content=f"hi from {self.name}")
        return NS(choices=[NS(message=msg)])


def test_only_providers_with_keys_are_used(env):
    env.setenv("GROQ_API_KEY", "g")
    assert router.enabled_providers() == ["groq"]
    env.setenv("GEMINI_API_KEY", "m")
    assert router.enabled_providers() == ["groq", "gemini"]
    env.setenv("LLM_PROVIDERS", "gemini,groq")
    assert router.enabled_providers() == ["gemini", "groq"]


def test_role_chains_and_overrides(env):
    env.setenv("GROQ_API_KEY", "g")
    env.setenv("GEMINI_API_KEY", "m")
    judge = [(c.provider, c.model) for c in router.candidates("judge")]
    assert judge[0] == ("groq", "openai/gpt-oss-120b")
    assert judge[-1] == ("gemini", "gemini-flash-lite-latest")
    env.setenv("GROQ_MODEL_JUDGE", "my-judge")
    assert router.candidates("judge")[0].model == "my-judge"


def test_fails_over_to_next_provider_and_passes_role_params(env):
    env.setenv("GROQ_API_KEY", "g")
    env.setenv("GEMINI_API_KEY", "m")
    log = []
    clients = {"groq": FakeClient("groq", log, fail=True), "gemini": FakeClient("gemini", log)}
    env.setattr(router, "_client", lambda provider, retries: clients[provider])

    text, served = router.complete("rewrite", [{"role": "user", "content": "q"}], max_tokens=10)

    assert text == "hi from gemini"
    assert served.provider == "gemini"
    assert log[0][0] == "groq" and log[0][2]["reasoning_effort"] == "low"   # groq-specific param
    assert "reasoning_effort" not in log[-1][2]                              # not sent to gemini


def test_all_failing_raises_clear_error(env):
    env.setenv("GROQ_API_KEY", "g")
    log = []
    env.setattr(router, "_client", lambda provider, retries: FakeClient(provider, log, fail=True))
    with pytest.raises(router.AllProvidersFailed):
        router.complete("answer", [{"role": "user", "content": "q"}])
    # every groq model in the answer chain was tried, Qwen (its own daily cap) last
    assert [m for _, m, _ in log] == ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]


def test_no_provider_configured(env):
    with pytest.raises(router.AllProvidersFailed, match="GROQ_API_KEY"):
        router.complete("answer", [{"role": "user", "content": "q"}])


def test_retry_hint_is_parsed_from_provider_errors():
    assert router._retry_after(Exception("Please try again in 22m26.976s. Need more tokens?")) == pytest.approx(1346.976)
    assert router._retry_after(Exception("try again in 2.985s")) == pytest.approx(2.985)
    assert router._retry_after(Exception("try again in 1h5m")) == 3900
    assert router._retry_after(Exception("no hint here")) is None


def test_retry_hint_is_the_soonest_any_model_frees_up(env):
    """A per-minute limit on one model must not make callers wait out another model's daily cap."""
    env.setenv("GROQ_API_KEY", "g")
    hints = {"openai/gpt-oss-20b": "Please try again in 1.5s", "openai/gpt-oss-120b": "Please try again in 22m3s",
             "qwen/qwen3.8-27b": "Please try again in 9m"}

    class Limited(FakeClient):
        def create(self, model, messages, stream, **kw):
            req = httpx.Request("POST", "https://example.test")
            raise openai.RateLimitError(hints[model], response=httpx.Response(429, request=req), body=None)

    env.setattr(router, "_client", lambda provider, retries: Limited(provider, []))
    with pytest.raises(router.AllProvidersFailed) as e:
        router.complete("answer", [{"role": "user", "content": "q"}])
    assert e.value.retry_after_s == pytest.approx(1.5)


def test_a_busy_model_is_never_waited_for_while_another_can_answer(env):
    asked = []

    def client(provider, retries):
        asked.append(retries)
        return FakeClient(provider, [], fail=True)

    env.setattr(router, "_client", client)
    env.setenv("GROQ_API_KEY", "g")
    env.setenv("LLM_MAX_RETRIES", "4")
    with pytest.raises(router.AllProvidersFailed):
        router.complete("answer", [{"role": "user", "content": "hi"}])
    assert len(asked) > 1 and asked[-1] == 4 and set(asked[:-1]) == {0}


def test_an_empty_reply_moves_on_to_the_next_model(env):
    # a reasoning model that spends its budget thinking returns no text: that's not an answer
    env.setenv("GROQ_API_KEY", "g")
    env.setenv("GEMINI_API_KEY", "m")
    log = []

    class Empty(FakeClient):
        def create(self, model, messages, stream, **kw):
            self.log.append((self.name, model, kw))
            return NS(choices=[NS(message=NS(content=""))])

    clients = {"groq": Empty("groq", log), "gemini": FakeClient("gemini", log)}
    env.setattr(router, "_client", lambda provider, retries: clients[provider])
    text, served = router.complete("rewrite", [{"role": "user", "content": "q"}], max_tokens=10)
    assert text == "hi from gemini" and served.provider == "gemini" and log[0][0] == "groq"
