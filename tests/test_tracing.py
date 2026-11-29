"""Request tracing: local summary always, Langfuse observation tree when a client is configured."""

import contextvars

import pytest

import services.tracing as tracing


@pytest.fixture(autouse=True)
def no_langfuse(monkeypatch):
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setattr(tracing, "_client_checked", True)
    tracing.bind(None)
    yield
    tracing.bind(None)


def _gen(trace, **kw):
    trace.generation(role="answer", provider="groq", model="m", messages=[{"role": "user", "content": "q"}],
                     output="a", usage={"input": kw.get("i", 10), "output": kw.get("o", 5)}, ms=kw.get("ms", 100.0))


def test_local_summary_without_langfuse():
    t = tracing.RequestTrace("chat.rag")
    tracing.bind(t)
    with tracing.span("retrieval", stage="retrieval"):
        pass
    _gen(t, i=100, o=40, ms=250)
    _gen(t, i=20, o=10, ms=50)
    s = t.finish(output="done")
    assert s["llm_calls"] == 2 and s["tokens_in"] == 120 and s["tokens_out"] == 50
    assert s["llm_ms"] == 300 and s["traced"] is False and s["models"] == ["groq:m"]


def test_span_is_a_no_op_outside_a_request():
    with tracing.span("retrieval") as obs:
        obs["output"] = "ignored"   # must not raise


class FakeObs:
    def __init__(self, log, name, as_type, depth):
        self.log, self.name, self.as_type, self.depth = log, name, as_type, depth
        log.append(("start", name, as_type, depth))

    def start_observation(self, *, name, as_type="span", **kw):
        if as_type == "generation":
            self.log.append(("gen-args", kw.get("model"), kw.get("usage_details")))
        return FakeObs(self.log, name, as_type, self.depth + 1)

    def update(self, **kw):
        self.log.append(("update", self.name, kw.get("output")))
        return self

    def end(self, **kw):
        self.log.append(("end", self.name))
        return self


class FakeClient:
    def __init__(self):
        self.log = []

    def start_observation(self, *, name, as_type="span", **kw):
        return FakeObs(self.log, name, as_type, 0)


def test_langfuse_tree_is_nested_under_the_request(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(tracing, "_client", fake)
    t = tracing.RequestTrace("chat.agent", user_id="u1", session_id="s1", input={"query": "q"})
    tracing.bind(t)
    with tracing.span("agent.retrieve") as outer:
        with tracing.span("retrieval", as_type="retriever", stage="retrieval") as inner:
            inner["output"] = ["chunk 1"]
        _gen(t, i=7, o=3)
        outer["output"] = {"ok": True}
    s = t.finish(output="answer")

    starts = [e for e in fake.log if e[0] == "start"]
    assert starts == [
        ("start", "chat.agent", "chain", 0),
        ("start", "agent.retrieve", "span", 1),
        ("start", "retrieval", "retriever", 2),
        ("start", "llm.answer", "generation", 2),
    ]
    assert ("gen-args", "groq/m", {"input": 7, "output": 3}) in fake.log
    assert fake.log[-1] == ("end", "chat.agent") and s["traced"] is True


def test_trace_survives_streaming_context_switches():
    """Starlette advances streaming generators in fresh context copies; the trace must follow."""
    t = tracing.RequestTrace("chat.rag")

    def body():
        for _ in range(3):
            _gen(tracing.current())
            yield "tok"

    it = tracing.iterate_with_trace(t, body())
    for _ in range(3):
        contextvars.copy_context().run(lambda: None)   # unrelated context
        assert contextvars.Context().run(next, it) == "tok"
    assert t.summary()["llm_calls"] == 3


def test_anonymous_user_is_stable_and_not_the_raw_id():
    a = tracing.anonymous_user("browser-123")
    assert a == tracing.anonymous_user("browser-123") and "browser-123" not in a
    assert tracing.anonymous_user(None) is None


def test_scores_groundedness_and_guard_without_langfuse():
    t = tracing.RequestTrace("t")
    t.score_claims([
        {"supported": "yes"}, {"supported": "partial"}, {"supported": "no"}, {"supported": "n/a"},
    ])
    assert t.scores["groundedness"] == 0.5
    t.score_guard({"leaked": False, "blocked_urls": ["https://x.example"], "images_removed": 0, "flagged": [2]})
    assert t.scores["injection_flagged_passages"] == 1 and t.scores["injection_blocked"] == 1
    t.score_guard({})
    assert t.scores["injection_blocked"] == 0
    t.score_claims(None)          # check failed: no score, no error
    t.score_claims([{"supported": "n/a"}])
