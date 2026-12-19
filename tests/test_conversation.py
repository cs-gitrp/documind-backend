"""
Conversation handling (services/conversation.py): small talk, opinion questions, follow-ups.

The most important tests here are the benchmark guards: none of the 54 benchmark questions may be treated
as small talk or as an opinion question, and a first-turn question must get exactly the prompt the
benchmark measured. That keeps every published score valid. No LLM calls are made.
"""

import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import conversation
from services.conversation import (
    PARTS_RULE,
    REASONING_HEADING,
    Turn,
    clean_history,
    prepare_turn,
    smalltalk_kind,
    split_reasoning,
    wants_reasoning,
)
from services.coverage import split_parts
from services.injection import Fence
from services.llm import build_messages

QUESTIONS = [
    json.loads(line)["question"]
    for line in (Path(__file__).resolve().parents[1] / "evals/benchmark/questions.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
CHUNKS = [{"chunk": "Passage one about GOVERN.", "page": 1}, {"chunk": "Passage two about risk.", "page": 2}]


def test_benchmark_has_54_questions():
    assert len(QUESTIONS) == 54


@pytest.mark.parametrize("q", QUESTIONS)
def test_benchmark_questions_are_plain_document_questions(q):
    assert smalltalk_kind(q) is None
    assert not wants_reasoning(q), q


@pytest.mark.parametrize("q", QUESTIONS)
def test_first_turn_prompt_is_unchanged_for_benchmark_questions(q):
    fence = Fence(nonce="n0nce", canary="dm-canary")
    before, _ = build_messages(q, CHUNKS, "balanced", fence=fence)
    after, _ = build_messages(q, CHUNKS, "balanced", fence=fence, turn=prepare_turn(q, []))
    if len(split_parts(q)) > 1:
        # 7 of the 54 ask two things and get one more rule, nothing else. Judged both ways on 19 Dec 2026 (14 answers
        # each): correct 0.93 without it and 0.89 with it (one half mark), grounded 0.96 and 0.98.
        assert after[1]["content"].count(PARTS_RULE) == 1
        after[1]["content"] = after[1]["content"].replace(f"\n{PARTS_RULE}", "")
    assert after == before
    assert len(after) == 2 and "earlier turns" not in after[1]["content"] and REASONING_HEADING not in after[1]["content"]


@pytest.mark.parametrize(
    "text,kind",
    [("hi", "greeting"), ("Hii!!", "greeting"), ("hello there", "greeting"), ("good morning", "greeting"),
     ("thanks", "thanks"), ("Thank you so much!", "thanks"), ("bye", "bye"), ("see you", "bye"),
     ("ok", "ack"), ("got it 👍", "ack"), ("what can you do?", "help"), ("who are you", "help")],
)
def test_smalltalk_is_recognised(text, kind):
    assert smalltalk_kind(text) == kind


@pytest.mark.parametrize(
    "text",
    ["hi, what is the revenue?", "thanks, and who is the CEO?", "ok so what does GOVERN cover",
     "What is residual risk?", "help me find the SOC 2 deadline", "why?", ""],
)
def test_questions_are_not_smalltalk(text):
    assert smalltalk_kind(text) is None


@pytest.mark.parametrize(
    "text",
    ["which is the best idea in your opinion", "based on your reasoning, not docs, tell me which is the best idea",
     "What do you think about Atlas?", "Which option would you recommend?", "should we start with idea 4?"],
)
def test_opinion_questions_are_recognised(text):
    assert wants_reasoning(text)


def test_followup_and_opinion_prompts_add_rules_and_history():
    hist = clean_history([
        {"role": "user", "content": "Which idea is best?"},
        {"role": "assistant", "content": "Idea 4 stands out [2]. It is cheap [1][3]."},
    ])
    assert hist[1]["content"] == "Idea 4 stands out. It is cheap."  # old citation numbers removed
    turn = Turn("Why is Idea 4 the best?", "why?", True, hist)
    msgs, _ = build_messages(turn.question, CHUNKS, "balanced", turn=turn)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "continues a conversation" in msgs[-1]["content"]
    assert REASONING_HEADING in msgs[-1]["content"]
    assert "Question: Why is Idea 4 the best?" in msgs[-1]["content"]


def test_followup_is_rewritten_with_one_llm_call(monkeypatch):
    calls = []

    def fake_complete(role, messages, **kw):
        calls.append(role)
        return json.dumps({"question": "Why is Progress Pulse the best idea?", "asks_for_opinion": True}), {}

    monkeypatch.setattr("services.llm_router.complete", fake_complete)
    turn = prepare_turn("why?", [{"role": "user", "content": "best idea?"}, {"role": "assistant", "content": "Progress Pulse [1]."}])
    assert calls == ["rewrite"]
    assert turn.question == "Why is Progress Pulse the best idea?" and turn.original == "why?"
    assert turn.reasoning and len(turn.history) == 2


FIG = ("Explain this part in plain words: “The fig is the edible fruit of Ficus carica (the common fig), a species of tree "
       "or shrub in the flowering plant family Moraceae, native to the Mediterranean region. It has been cultivated since "
       "ancient times and is now widely grown throughout the world. Ficus carica is the type species of the genus Ficus, whi…”")


@pytest.mark.parametrize("q", [FIG, FIG[:-2], 'What does "the Tenant shall keep the garden tidy at all times" mean?'])
def test_a_quoted_passage_is_never_rewritten(monkeypatch, q):
    # the rewrite once turned the extension's "Explain this part: <passage>" into "What does the passage mean in plain
    # words?", and search found the reference list instead (12 Dec 2026)
    def boom(*a, **kw):
        raise AssertionError("no rewrite for a quoted passage")

    monkeypatch.setattr("services.llm_router.complete", boom)
    turn = prepare_turn(q, [{"role": "user", "content": "When are figs in season?"}, {"role": "assistant", "content": "August [1]."}])
    assert turn.question == q == turn.search and len(turn.history) == 2


@pytest.mark.parametrize("q", ['Is a 12" pipe enough for the drain?', "What does “force majeure” cover?", "explain that"])
def test_short_or_no_quotes_still_rewrite(q):
    assert not conversation.quotes_a_passage(q)


def test_a_quoted_passage_counts_as_found_in_the_answer_prompt():
    # as a follow-up, the explanation of a passage that was first in the context got "I cannot find" 3 times in 5
    quoted = conversation.extra_rules(conversation.Turn(FIG, FIG, False, []))
    assert conversation.QUOTE_RULE in quoted
    assert conversation.QUOTE_RULE not in conversation.extra_rules(conversation.Turn("What is a fig?", "What is a fig?", False, []))


def test_followup_falls_back_to_the_message_when_the_llm_is_down(monkeypatch):
    from services.llm_router import AllProvidersFailed

    def down(*a, **kw):
        raise AllProvidersFailed("down")

    monkeypatch.setattr("services.llm_router.complete", down)
    turn = prepare_turn("and the second one?", [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}])
    assert turn.question == "and the second one?"


def test_split_reasoning_separates_the_labelled_section():
    answer = f"Idea 4 scores 25/35 [1].\n\n**{REASONING_HEADING}**\nIt has the widest impact."
    facts, reasoning = split_reasoning(answer)
    assert facts == "Idea 4 scores 25/35 [1]."
    assert reasoning.startswith(f"**{REASONING_HEADING}**")
    assert split_reasoning("Plain answer [1].") == ("Plain answer [1].", "")


def test_agent_first_turn_prompt_is_unchanged(monkeypatch):
    """The agent's answer prompt for a plain question matches the template the benchmark measured."""
    from services import graph_agent

    captured = {}

    def fake_stream(role, messages, **kw):
        captured["messages"] = messages
        yield "Answer [1]."

    monkeypatch.setattr(graph_agent, "stream_text", fake_stream)
    monkeypatch.setattr(graph_agent, "_emit", lambda e: None)
    passages = [{"chunk": "Passage one.", "page": 1, "chunk_id": 0, "rerank_score": 0.9}]
    state = {"question": "What is residual risk?", "sub_questions": ["What is residual risk?"],
             "evidence": {"What is residual risk?": passages}, "history": [], "temperature": 0.2}
    graph_agent.answer(state)
    user = captured["messages"][-1]["content"]
    assert len(captured["messages"]) == 2
    assert user.startswith(graph_agent.ANSWER_PROMPT.split("{plan}")[0] + "\nPassages:")


def test_opinion_question_keeps_its_wording_for_the_answer_and_drops_it_for_search():
    """Regression (live, 4 Dec 2026): with "in your opinion" stripped from the answer prompt too, the agent
    read a fact question the document doesn't answer and refused 3 times out of 4."""
    turn = conversation.prepare_turn("which risk is the most serious in your opinion?", [])
    assert turn.reasoning
    assert turn.question == "which risk is the most serious in your opinion?"
    assert turn.search == "Which risk is the most serious?"
    plain = conversation.prepare_turn("What is residual risk?", [])
    assert plain.search == plain.question == "What is residual risk?"


def test_agent_answer_step_sees_the_users_opinion_wording(monkeypatch):
    from services import graph_agent

    captured = {}

    def fake_stream(role, messages, **kw):
        captured["messages"] = messages
        yield "Facts [1]."

    monkeypatch.setattr(graph_agent, "stream_text", fake_stream)
    monkeypatch.setattr(graph_agent, "_emit", lambda e: None)
    passages = [{"chunk": "Three risks were flagged.", "page": 1, "chunk_id": 0, "rerank_score": 0.1}]
    q = "Which risk is the most serious?"
    state = {"question": q, "answer_question": "which risk is the most serious in your opinion?",
             "reasoning": True, "sub_questions": [q], "evidence": {q: passages}, "history": [], "temperature": 0.2}
    graph_agent.answer(state)
    user = captured["messages"][-1]["content"]
    assert user.rstrip().endswith("Question: which risk is the most serious in your opinion?\nAnswer:")
    assert conversation.REASONING_HEADING in user and "not a reason to refuse" in user


def _run_answer(monkeypatch, outputs, reasoning=True):
    """Run the agent's answer node with scripted model outputs; return (emitted text, temperatures used)."""
    from services import graph_agent

    temps, emitted = [], []

    def fake_stream(role, messages, temperature=None, **kw):
        temps.append(temperature)
        yield from outputs[len(temps) - 1]

    monkeypatch.setattr(graph_agent, "stream_text", fake_stream)
    monkeypatch.setattr(graph_agent, "_emit", lambda e: emitted.append(e.get("text", "")) if e["type"] == "token" else None)
    passages = [{"chunk": "Three risks were flagged.", "page": 1, "chunk_id": 0, "rerank_score": 0.1}]
    q = "Which risk is the most serious?"
    state = {"question": q, "reasoning": reasoning, "sub_questions": [q], "evidence": {q: passages},
             "history": [], "temperature": 0.7}
    out = graph_agent.answer(state)
    return "".join(emitted), temps, out["answer"]


def test_opinion_bare_refusal_is_retried_once_and_never_shown(monkeypatch):
    refusal = ["I cannot find this ", "information in the provided document."]
    good = ["Facts [1].\n\n**My reasoning (not stated in the document)**\nThe first one."]
    shown, temps, answer = _run_answer(monkeypatch, [refusal, good])
    assert temps == [0.7, 0.0]
    assert "cannot find" not in shown and shown.startswith("Facts [1].")
    assert answer.startswith("Facts [1].")


def test_opinion_answer_streams_normally_without_retry(monkeypatch):
    good = ["Facts [1]. ", "More facts that make this longer than the refusal sentence ", "and the rest."]
    shown, temps, _ = _run_answer(monkeypatch, [good])
    assert temps == [0.7] and shown == "".join(good)


def test_plain_question_refusal_is_not_retried(monkeypatch):
    refusal = ["I cannot find this information in the provided document."]
    shown, temps, _ = _run_answer(monkeypatch, [refusal], reasoning=False)
    assert temps == [0.7] and "cannot find" in shown


# ── Endpoint ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    init_db()
    return TestClient(app)  # no lifespan: the MCP session manager may only start once per process


@pytest.fixture
def doc():
    db = SessionLocal()
    doc_id = str(uuid.uuid4())
    d = Document(id=doc_id, filename="Quarterly Review.pdf", file_type="pdf", status="ready", client_id="talker")
    db.add(d)
    db.commit()
    db.close()
    yield doc_id
    db = SessionLocal()
    db.query(Document).filter(Document.id == doc_id).delete()
    db.commit()
    db.close()


def test_smalltalk_gets_an_on_topic_reply_without_retrieval_or_llm(client, doc, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("small talk must not search or call a model")

    monkeypatch.setattr("routers.chat.retrieve_hybrid", boom)
    monkeypatch.setattr("routers.chat.run_graph_agent", boom)
    r = client.post("/api/chat/", json={"query": "hii", "document_id": doc}, headers={"X-Client-Id": "talker"})
    assert r.status_code == 200
    text = r.text
    assert "**Quarterly Review**" in text and "Ask me anything" in text
    assert text.rstrip().endswith("__SOURCES__[]")


@pytest.mark.parametrize(
    "text,expected",
    [("based on your reasoning, not docs, tell me which is the best idea", "Which is the best idea"),
     ("Which option would you recommend, not from the document?", "Which option would you recommend?"),
     ("in your opinion?", "in your opinion?")],  # too little left: keep the original
)
def test_search_text_drops_how_to_answer_phrases(text, expected):
    assert conversation.search_text(text) == expected


def test_chat_opened_with_smalltalk_is_retitled_by_the_first_question(client, doc, monkeypatch):
    from models.database import ChatSession

    monkeypatch.setattr("routers.chat.retrieve_hybrid", lambda *a, **kw: [])
    monkeypatch.setattr("routers.chat.stream_response", lambda *a, **kw: iter(["I cannot find this information in the provided document."]))
    monkeypatch.setattr("services.llm_router.complete", lambda *a, **kw: ('{"question": "What was Q3 revenue?", "asks_for_opinion": false}', {}))
    h = {"X-Client-Id": "talker"}
    first = client.post("/api/chat/", json={"query": "hello", "document_id": doc}, headers=h).text
    sid = first.split("__SESSION_ID__")[1].split("__SOURCES__")[0]
    client.post("/api/chat/", json={"query": "What was Q3 revenue?", "document_id": doc, "session_id": sid}, headers=h)
    db = SessionLocal()
    assert db.query(ChatSession).filter(ChatSession.id == sid).first().title == "What was Q3 revenue?"
    db.close()
