"""LangGraph research agent: routing, corrective rewrite and event stream. No network, no models."""

import json
from types import SimpleNamespace as NS

import pytest

import services.graph_agent as ga


def _passage(cid, score, text="passage text"):
    return {"chunk_id": cid, "page": 1, "chunk": f"{text} {cid}", "rerank_score": score, "rrf_score": 0.01}


@pytest.fixture
def fakes(monkeypatch):
    calls = {"complete": [], "retrieve": []}

    def complete(role, messages, **kw):
        calls["complete"].append(role)
        if role == "plan":
            return json.dumps({"sub_questions": calls["plan_output"]}), NS(provider="fake", model="m")
        if role == "rewrite":
            return "better search terms", NS(provider="fake", model="m")
        raise AssertionError(role)

    def retrieve(doc_id, query, top_k=5, rerank_query=None):
        calls["retrieve"].append(query)
        return calls["results"](query)

    monkeypatch.setattr(ga, "complete", complete)
    monkeypatch.setattr(ga, "retrieve_hybrid", retrieve)
    monkeypatch.setattr(ga, "stream_text", lambda role, messages, **kw: iter(["Answer ", "[1]."]))
    monkeypatch.setattr(ga, "check_answer", lambda answer, passages: [{"text": "c", "supported": "yes"}])
    ga._GRAPHS.clear()
    return calls


def run(question="q"):
    return list(ga.run_graph_agent(question, "doc"))


def test_multi_part_question_is_split_and_each_part_retrieved(fakes):
    fakes["plan_output"] = ["part one?", "part two?"]
    fakes["results"] = lambda q: [_passage(hash(q) % 1000, 0.9), _passage(hash(q) % 1000 + 1, 0.8)]
    events = run("part one and part two?")

    assert fakes["retrieve"] == ["part one?", "part two?"]
    steps = [e["name"] for e in events if e["type"] == "step"]
    assert steps == ["plan", "retrieve", "retrieve", "grade", "answer", "verify"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Answer [1]."
    assert events[-1]["type"] == "sources" and len(events[-1]["sources"]) == 4
    assert any(e["type"] == "claims" for e in events)


def test_weak_evidence_triggers_one_corrective_rewrite(fakes):
    fakes["plan_output"] = ["obscure question?"]
    # first search is weak; the rewritten query finds strong evidence
    fakes["results"] = lambda q: [_passage(1, 0.95)] if q == "better search terms" else [_passage(2, 0.05)]
    events = run("obscure question?")

    assert fakes["retrieve"] == ["obscure question?", "better search terms"]
    assert "rewrite" in fakes["complete"]
    rewrite = next(e for e in events if e.get("name") == "rewrite")
    assert rewrite["to"] == "better search terms"
    grades = [e for e in events if e.get("name") == "grade"]
    assert grades[0]["weak"] == ["obscure question?"] and grades[-1]["weak"] == []


def test_rewrite_happens_at_most_once(fakes):
    fakes["plan_output"] = ["hopeless?"]
    fakes["results"] = lambda q: [_passage(3, 0.01)]
    events = run("hopeless?")
    assert len([e for e in events if e.get("name") == "rewrite"]) == 1
    assert [e["name"] for e in events if e["type"] == "step"][-2:] == ["answer", "verify"]


def test_strong_evidence_skips_rewrite(fakes):
    fakes["plan_output"] = ["easy?"]
    fakes["results"] = lambda q: [_passage(4, 0.99)]
    run("easy?")
    assert "rewrite" not in fakes["complete"]


def test_planner_failure_falls_back_to_the_original_question(fakes, monkeypatch):
    def broken(role, messages, **kw):
        raise ga.AllProvidersFailed("down")

    monkeypatch.setattr(ga, "complete", broken)
    fakes["results"] = lambda q: [_passage(5, 0.9)]
    events = run("original question?")
    plan = next(e for e in events if e.get("name") == "plan")
    assert plan["sub_questions"] == ["original question?"]
    assert fakes["retrieve"] == ["original question?"]


def test_passages_are_merged_round_robin_and_deduplicated():
    state = {
        "sub_questions": ["a", "b"],
        "evidence": {"a": [_passage(1, 0.9), _passage(2, 0.8)], "b": [_passage(1, 0.9), _passage(3, 0.7)]},
    }
    assert [p["chunk_id"] for p in ga._merge_passages(state)] == [1, 2, 3]
