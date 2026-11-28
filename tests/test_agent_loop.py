"""
Agent loop with a fake streaming Groq client: checks real token streaming,
tool execution, source collection and the forced final answer. No network.
"""

import json
from types import SimpleNamespace as NS

import pytest

import services.agent as agent


def _chunk(content=None, tool_calls=None):
    return NS(choices=[NS(delta=NS(content=content, tool_calls=tool_calls))])


def _tool_delta(index, id=None, name=None, arguments=None):
    return NS(index=index, id=id, function=NS(name=name, arguments=arguments))


class FakeCompletions:
    """Plays back one scripted stream per call and records what it was sent."""

    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.scripts.pop(0))


@pytest.fixture
def fake_llm(monkeypatch):
    def install(*scripts):
        completions = FakeCompletions(scripts)
        monkeypatch.setattr(agent, "client", NS(chat=NS(completions=completions)))
        return completions
    return install


@pytest.fixture
def fake_search(monkeypatch):
    def search(doc_id, query, top_k=5):
        return {"doc_id": doc_id, "query": query, "passages": [
            {"doc_id": doc_id, "chunk_id": 3, "page": 2, "score": 0.9,
             "rrf_score": 0.03, "rerank_score": 0.9, "text": "Revenue grew 12% in 2024."},
        ]}
    monkeypatch.setitem(agent.TOOL_REGISTRY, "search_document", search)


def _events(**kwargs):
    return list(agent.run_agent(query="How much did revenue grow?", doc_id="doc1", **kwargs))


def test_direct_answer_streams_tokens(fake_llm):
    fake_llm([_chunk("Hello"), _chunk(" world")])
    events = _events()
    assert [e["text"] for e in events if e["type"] == "token"] == ["Hello", " world"]
    assert events[-1] == {"type": "sources", "sources": []}


def test_tool_call_then_answer_collects_sources(fake_llm, fake_search):
    args = json.dumps({"doc_id": "doc1", "query": "revenue growth"})
    llm = fake_llm(
        # Turn 1: tool call, arguments split across deltas like the real API does.
        [_chunk(tool_calls=[_tool_delta(0, id="call_1", name="search_document", arguments=args[:10])]),
         _chunk(tool_calls=[_tool_delta(0, arguments=args[10:])])],
        # Turn 2: final answer.
        [_chunk("Revenue grew 12% (page 2).")],
    )
    events = _events()

    assert {"type": "tool", "names": ["search_document"]} in events
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Revenue grew 12% (page 2)."
    sources = events[-1]["sources"]
    assert [(s["doc_id"], s["chunk_id"], s["page"]) for s in sources] == [("doc1", 3, 2)]

    # The second call must include the tool result, linked to the tool call id.
    tool_msgs = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "call_1"
    assert "Revenue grew 12%" in tool_msgs[0]["content"]
    assert all(c["stream"] is True for c in llm.calls)


def test_history_is_sent_before_question(fake_llm):
    llm = fake_llm([_chunk("ok")])
    history = [{"role": "user", "content": "earlier q"}, {"role": "assistant", "content": "earlier a"}]
    _events(history=history)
    roles = [m["role"] for m in llm.calls[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_tools_are_disabled_after_turn_three(fake_llm, fake_search):
    call = [_chunk(tool_calls=[_tool_delta(0, id="c", name="search_document",
                                           arguments='{"doc_id": "doc1", "query": "q"}')])]
    llm = fake_llm(call, call, call, [_chunk("final")])
    events = _events()
    assert [c["tool_choice"] for c in llm.calls] == ["auto", "auto", "auto", "none"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "final"


def test_empty_answer_gets_a_fallback_message(fake_llm):
    fake_llm([_chunk(None)])
    tokens = [e["text"] for e in _events() if e["type"] == "token"]
    assert tokens == ["I couldn't produce a final answer for this question."]


def test_model_failure_tries_fallback_then_reports_error(monkeypatch):
    tried = []

    def create(**kwargs):
        tried.append(kwargs["model"])
        raise RuntimeError("boom")

    monkeypatch.setattr(agent, "client", NS(chat=NS(completions=NS(create=create))))
    monkeypatch.setattr(agent, "_AGENT_MODEL", "model-a")
    monkeypatch.setattr(agent, "_FALLBACK_MODEL", "model-b")
    events = _events()
    assert tried == ["model-a", "model-b"]
    assert [e["type"] for e in events] == ["error", "sources"]
