"""A question that asks two things gets the half the document has, instead of one refusal for both."""

from services.conversation import PARTS_RULE, QUOTE_RULE, prepare_turn
from services.llm import build_messages

CHUNKS = [{"chunk": "Northwind's revenue was $48.2 million in Q3 2026.", "page": 1, "chunk_id": 0}]


def _prompt(question: str) -> str:
    messages, _ = build_messages(question, CHUNKS, "balanced", turn=prepare_turn(question, [], None))
    return messages[-1]["content"]


def test_a_two_part_question_is_answered_part_by_part():
    assert PARTS_RULE in _prompt("What was Northwind revenue in Q3 2026, and who is its CEO?")
    assert PARTS_RULE in _prompt("What was the revenue? Who founded the company?")


def test_a_question_about_one_thing_keeps_the_measured_prompt():
    for q in ("What was Northwind revenue in Q3 2026?", "What were revenue and gross margin in Q3 2026?"):
        messages, _ = build_messages(q, CHUNKS, "balanced")          # no turn: the prompt the benchmark measured
        assert PARTS_RULE not in _prompt(q) and "cannot find this information" in messages[-1]["content"]


def test_a_quoted_passage_is_not_taken_for_several_questions():
    q = 'Explain this part: "Figs have been grown since ancient times, and what is now Turkey grows most of them. How is it dried? In the sun."'
    prompt = _prompt(q)
    assert QUOTE_RULE in prompt and PARTS_RULE not in prompt
