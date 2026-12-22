"""
A refusal gets a second look (services/deeper.py) when search found passages: what they state, cited, then labelled
reasoning. Questions about DocuMind itself are answered from its fact sheet (services/about.py), never searched.
"""

import json

import pytest

from routers import chat
from services import about, conversation, deeper
from tests import test_library_chat as lib
from tests.test_library_chat import _ask

library = pytest.fixture(name="library")(lib.library.__wrapped__)   # the same two-document library

REASONED = ("The document doesn't state the notice for staff directly. It gives sixty days for tenants [1].\n\n"
            f"**{conversation.REASONING_HEADING}**\n\nIf the same rule applied, staff would also give sixty days; that is a guess.")


@pytest.fixture()
def second_look(monkeypatch):
    monkeypatch.setenv("FEATURE_SECOND_LOOK", "1")
    monkeypatch.setenv("FEATURE_ANSWER_CACHE", "0")
    # a chat about one document searches through the router's own import: the same fake search as the library's
    import services.retrieval as retrieval

    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: retrieval.retrieve_hybrid(*a, **k))
    monkeypatch.setattr(chat, "rewrite_and_expand", lambda q, *a, **k: {"sub_queries": [q], "hyde_query": q}, raising=False)
    calls: list = []

    def complete(role, messages, **k):
        calls.append(json.dumps(messages))
        return calls[-1] and REASONED, None

    monkeypatch.setattr("services.llm_router.complete", complete)
    return calls


def test_a_refusal_becomes_the_cited_facts_and_labelled_reasoning(library, second_look, monkeypatch):
    monkeypatch.setattr(chat, "stream_response", lambda m, t: iter(["I cannot find ", "this information in the provided document."]))
    monkeypatch.setattr(chat.web_lookup, "found_nothing", lambda *a, **k: True)
    answer, _, sources = _ask(library["owner"], {"query": "How much notice must staff give?", "document_id": library["ids"]["lease"]})
    assert "cannot find" not in answer                                  # the refusal never showed
    assert conversation.REASONING_HEADING in answer and "[1]" in answer
    assert "This overrides the \\\"cannot find\\\" rule" in second_look[0]   # asked with the second-look rule
    assert sources


def test_the_same_in_a_chat_across_the_library(library, second_look, monkeypatch):
    monkeypatch.setattr(chat, "stream_response", lambda m, t: iter(["I cannot find this information in your documents."]))
    monkeypatch.setattr(chat.web_lookup, "found_nothing", lambda *a, **k: True)
    answer, _, _ = _ask(library["owner"], {"query": "How much notice must staff give?"})
    assert conversation.REASONING_HEADING in answer and "cannot find" not in answer


def test_passages_with_nothing_on_it_still_say_so(library, second_look, monkeypatch):
    monkeypatch.setattr("services.llm_router.complete", lambda role, messages, **k: (deeper.NONE, None))
    monkeypatch.setattr(chat, "stream_response", lambda m, t: iter(["I cannot find this information in the provided document."]))
    answer, _, _ = _ask(library["owner"], {"query": "What is the airspeed of a swallow?", "document_id": library["ids"]["lease"]})
    assert "I cannot find this information" in answer and conversation.REASONING_HEADING not in answer


def test_an_answer_is_never_looked_at_twice(library, second_look):
    answer, _, _ = _ask(library["owner"], {"query": "How much notice must the tenant give?", "document_id": library["ids"]["lease"]})
    assert "sixty days" in answer and not second_look                  # no second call, nothing held back


def test_a_reply_without_the_label_is_not_used(monkeypatch):
    monkeypatch.setattr("services.llm_router.complete", lambda role, messages, **k: ("Staff give sixty days [1].", None))
    turn = conversation.Turn("q", "q", False, [])
    assert deeper.answer("q", [{"chunk_id": 0, "chunk": "sixty days", "page": 1}], "balanced", turn) is None
    assert turn.deeper is False


@pytest.mark.parametrize("q", ["who built you?", "Who made DocuMind", "are you an AI?", "what is documind?", "who are you",
                               "tell me about yourself", "what model do you use?", "who is Chandan Singh"])
def test_questions_to_documind_itself(q):
    assert about.asks_about(q)


@pytest.mark.parametrize("q", ["hii", "who built the pyramids?", "Who is the CEO?", "who created this framework?",
                               "who is chandan", "are you sure?", "what is risk management?"])
def test_questions_about_the_documents_are_not(q):
    assert not about.asks_about(q)


def test_about_is_answered_from_the_sheet_and_never_searched(library, monkeypatch):
    seen: list = []
    monkeypatch.setattr("services.llm_router.complete", lambda role, messages, **k: seen.append(messages) or ("I'm DocuMind, an AI. Chandan Singh built me.", None))
    answer, _, sources = _ask(library["owner"], {"query": "who built you?"})
    assert "Chandan Singh" in answer and sources == [] and not library["searched"]
    assert "Chandan Singh designed and built DocuMind" in seen[0][0]["content"]


def test_the_sheet_matches_the_website():
    from pathlib import Path

    site = Path(__file__).resolve().parents[1] / "services" / "data" / "about" / "site.md"
    assert site.read_text(encoding="utf-8").startswith("# About DocuMind")


def test_reasoning_that_concludes_nothing_is_not_an_answer():
    h = conversation.REASONING_HEADING
    assert deeper.tidy(f"Not stated [1].\n\n**{h}**\n\nIt is impossible to determine which provider it is.") is None
    kept = deeper.tidy(f"The document doesn't state this directly [1][2][3]. Revenue was 48.2 million, up 18% [1].\n\n**{h}**\n\n48.2 / 1.18 = 40.8 million.")
    mixed = deeper.tidy(f"Not stated directly.\n\n**{h}**\n\nThe CSF fits a bank best, since it covers financial systems [6]. Which helps most can't be determined exactly.")
    assert mixed and "fits a bank best" in mixed
    assert kept.startswith("The document doesn't state this directly.") and "up 18% [1]" in kept
