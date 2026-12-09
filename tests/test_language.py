"""T4: Hindi and Hinglish: detection, English search, answers in the user's language, Hindi small talk."""

import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import Document, SessionLocal, init_db
from services import conversation, followups, graph_agent, language
from services.llm import build_messages

init_db()
BENCH = Path(__file__).resolve().parents[1] / "evals" / "benchmark" / "questions.jsonl"
QUESTIONS = [json.loads(line)["question"] for line in BENCH.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("text,lang", [
    ("Q3 में राजस्व कितना था?", "hi"),
    ("नॉर्थविंड की तीसरी तिमाही की आय कितनी थी?", "hi"),
    ("Q3 mein revenue kitna tha?", "hinglish"),
    ("Atlas platform ka share kya hai?", "hinglish"),
    ("sabse bada risk kaun sa hai", "hinglish"),
    ("GOVERN function किन areas को address करता है?", "hi"),        # code-mixed Hindi (mostly Latin letters)
    ("Northwind के CEO कौन हैं?", "hi"),
    ("CSF 3.0 kab release hoga?", "hinglish"),
    ("What was Q3 revenue?", "en"),
    ("Tell me the key points of the AI RMF", "en"),
    ("Is the CSF 2.0 for me?", "en"),
])
def test_detect(text, lang):
    assert language.detect(text) == lang


def test_no_benchmark_question_is_mistaken_for_hindi():
    """Benchmark prompts are frozen: a false 'hinglish' would translate the question and change the prompt."""
    assert [q for q in QUESTIONS if language.detect(q) != "en"] == []


def test_hindi_question_searches_in_english_and_answers_in_hindi(monkeypatch):
    monkeypatch.setattr(language, "to_english", lambda q: "What was Q3 revenue?")
    turn = conversation.prepare_turn("Q3 में राजस्व कितना था?", [])
    assert turn.language == "hi" and turn.question == "Q3 में राजस्व कितना था?" and turn.search == "What was Q3 revenue?"
    prompt = build_messages(turn.question, [{"chunk": "Revenue was 48.2 million.", "page": 1}], "balanced", turn=turn)[0][-1]["content"]
    assert "Write the whole answer in Hindi" in prompt and language.REFUSAL_HI in prompt
    assert prompt.rstrip().endswith("Question: Q3 में राजस्व कितना था?\nAnswer:")


def test_voice_language_overrides_detection(monkeypatch):
    monkeypatch.setattr(language, "to_english", lambda q: q)
    assert conversation.prepare_turn("revenue kitna tha", [], "hi").language == "hi"
    assert conversation.prepare_turn("What was revenue?", [], "en").language == "en"


def test_english_turns_never_call_translation(monkeypatch):
    def boom(q):
        raise AssertionError("translated an English question")

    monkeypatch.setattr(language, "to_english", boom)
    turn = conversation.prepare_turn("What was Q3 revenue?", [])
    assert turn.language == "en" and "Hindi" not in conversation.extra_rules(turn)


def test_translation_failure_falls_back_to_the_original(monkeypatch):
    from services import llm_router

    def down(*a, **k):
        raise llm_router.AllProvidersFailed("down")

    monkeypatch.setattr(llm_router, "complete", down)
    assert language.to_english("Q3 mein revenue kitna tha?") == "Q3 mein revenue kitna tha?"


@pytest.mark.parametrize("text,kind", [("नमस्ते", "greeting"), ("धन्यवाद!", "thanks"), ("shukriya", "thanks"),
                                       ("alvida", "bye"), ("ठीक है।", "ack"), ("aap kya kar sakte ho", "help")])
def test_hindi_small_talk(text, kind):
    assert conversation.smalltalk_kind(text) == kind


def test_small_talk_reply_in_the_users_language():
    assert conversation.smalltalk_reply("greeting", "q3.txt", "hi").startswith("नमस्ते!")
    assert conversation.smalltalk_reply("thanks", "q3.txt", "hinglish").startswith("Aapka swagat hai")
    assert conversation.smalltalk_reply("bye", "q3.txt").startswith("Goodbye")


def test_hindi_refusals_are_recognised():
    assert followups._is_refusal(language.REFUSAL_HI)
    assert followups._is_refusal(language.REFUSAL_HINGLISH)
    assert graph_agent._is_bare_refusal(language.REFUSAL_HI)
    assert graph_agent._is_bare_refusal("**I cannot find this information in the provided document.**")
    assert not graph_agent._is_bare_refusal("Revenue was 48.2 million [1].")


def test_endpoint_greets_in_hindi():
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="q3.txt", file_type="txt", status="indexed", client_id="lang-client")
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    body = TestClient(app).post("/api/chat/", json={"query": "नमस्ते", "document_id": doc_id}, headers={"X-Client-Id": "lang-client"}).text
    assert body.startswith("नमस्ते!")
