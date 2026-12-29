"""Phase 3 (Learn I): M1 intent + C2 auto mode routing, M4 entities. Models are faked; their scores live in training/."""

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import DocArtifact, Document, Message, SessionLocal, init_db
from services import entities, intent, routing
from services.conversation import Turn

init_db()
H = {"X-Client-Id": "learn-client"}
CHUNKS = [{"chunk": "Revenue was 48.2 million dollars.", "page": 1, "chunk_id": 0, "rerank_score": 0.9, "rrf_score": 0.03}]


# ── M1: rules baseline and fallback ──

@pytest.mark.parametrize("text,label", [
    ("hi there", "smalltalk"),
    ("thanks!", "smalltalk"),
    ("What was revenue in Q3?", "fact"),
    ("Do you think the plan is realistic?", "opinion"),
    ("Compare the gold and silver plans", "multi_part"),
    ("Draw a flowchart of the claim process", "visual"),
    ("Summarize this document", "summary"),
    ("इस दस्तावेज़ का सारांश दीजिए", "summary"),
])
def test_rules_baseline(text, label):
    assert intent.rules(text) == label


def test_classify_falls_back_to_rules_without_a_model(monkeypatch):
    monkeypatch.setenv("INTENT_MODEL", "0")
    got = intent.classify("Compare the gold and silver plans")
    assert (got.label, got.source) == ("multi_part", "rules")


# ── C2: routing decisions ──

def _fake_intent(monkeypatch, label, conf=0.9):
    monkeypatch.setattr(intent, "classify", lambda text: intent.Intent(label, conf, "model", 2.0))


@pytest.mark.parametrize("label,brief_ready,query,route", [
    ("fact", False, "What was revenue?", "rag"),
    ("opinion", False, "Is this a good plan?", "rag"),
    ("multi_part", False, "What is X and how does it relate to Y?", "agent"),
    ("summary", True, "Summarize this document", "brief"),
    ("summary", False, "Summarize this document", "rag"),            # brief not ready yet
    ("summary", True, "Summarise section 3", "rag"),                 # a part, not the whole document
    ("visual", False, "Make a table of the fees", "rag"),
])
def test_route_decisions(monkeypatch, label, brief_ready, query, route):
    _fake_intent(monkeypatch, label)
    turn = Turn(query, query, False, [])
    r = routing.decide(query, turn, brief_ready)
    assert r.route == route and r.intent == label and r.reason


def test_only_the_smalltalk_patterns_give_the_canned_reply(monkeypatch):
    _fake_intent(monkeypatch, "fact")
    turn = Turn("hello", "hello", False, [])
    turn.smalltalk = "greeting"
    assert routing.decide("hello", turn, False).route == "smalltalk"
    # The model alone calling "why?" small talk must not leave a question unanswered.
    _fake_intent(monkeypatch, "smalltalk", 0.95)
    r = routing.decide("why?", Turn("why?", "why?", False, []), False)
    assert (r.route, r.intent) == ("rag", "fact")


def test_brief_answer_numbers_citations_by_passage(tmp_path):
    (tmp_path / "d1_meta.json").write_text(json.dumps({"chunks": ["alpha text", "beta text"], "pages": [1, 2]}))
    payload = {"title": "Q3", "summary": [{"text": "A first point.", "cites": [{"chunk_id": 1, "page": 2}]},
                                          {"text": "A second.", "cites": [{"chunk_id": 0, "page": 1}, {"chunk_id": 1, "page": 2}]}]}
    text, sources = routing.brief_answer(payload, "d1", str(tmp_path))
    assert text == "**Q3**\n\nA first point. [1] A second. [2][1]"
    assert [s["chunk_id"] for s in sources] == [1, 0] and sources[0]["origin"] == "brief" and sources[0]["text"] == "beta text"


# ── C2: the chat endpoint in auto mode ──

def _doc(db=None) -> str:
    db = SessionLocal()
    d = Document(id=str(uuid.uuid4()), filename="q.txt", file_type="txt", status="indexed", client_id=H["X-Client-Id"])
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    return doc_id


def _ask(monkeypatch, label, query, doc_id, mode="auto"):
    import routers.chat as chat

    _fake_intent(monkeypatch, label)
    seen = {}

    def fake_build(question, chunks, response_mode="balanced", fence=None, turn=None):
        seen.update(mode=response_mode, visual=turn.visual, reasoning=turn.reasoning)
        from services.injection import Fence

        return [{"role": "user", "content": question}], Fence()

    monkeypatch.setattr(chat, "build_messages", fake_build)
    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: CHUNKS)
    monkeypatch.setattr(chat, "stream_response", lambda messages, temperature: iter(["Revenue was 48.2 million [1]."]))
    body = TestClient(app).post("/api/chat/", json={"query": query, "document_id": doc_id, "mode": mode}, headers=H).text
    return body, seen


def test_auto_mode_streams_the_route_and_saves_it(monkeypatch):
    doc_id = _doc()
    body, seen = _ask(monkeypatch, "visual", "Put the fees in a table", doc_id)
    marker = json.loads(body.split("⟦route ", 1)[1].split("⟧", 1)[0])
    assert marker["route"] == "rag" and marker["intent"] == "visual" and marker["source"] == "model"
    assert seen == {"mode": "detailed", "visual": True, "reasoning": False}
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]
    msgs = TestClient(app).get(f"/api/chat/sessions/{sid}", headers=H).json()
    assert msgs[-1]["route"]["intent"] == "visual"


def test_explicit_mode_has_no_route(monkeypatch):
    doc_id = _doc()
    body, seen = _ask(monkeypatch, "visual", "Put the fees in a table", doc_id, mode="rag")
    assert "⟦route" not in body and seen["visual"] is False


def test_auto_mode_opinion_gets_the_reasoning_section(monkeypatch):
    body, seen = _ask(monkeypatch, "opinion", "kya ye plan sahi hai", _doc())
    assert seen["reasoning"] is True


def test_auto_mode_summary_answers_from_a_ready_brief(monkeypatch, tmp_path):
    import config

    doc_id = _doc()
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    (tmp_path / f"{doc_id}_meta.json").write_text(json.dumps({"chunks": ["Revenue was 48.2 million dollars."], "pages": [1]}))
    from services import artifacts

    db = SessionLocal()
    db.add(DocArtifact(doc_id=doc_id, kind="brief", params_hash=artifacts.params_hash(artifacts.KINDS["brief"], {}),
                       params="{}", status="ready",
                       payload=json.dumps({"title": "Q3", "summary": [{"text": "Revenue grew.", "cites": [{"chunk_id": 0, "page": 1}]}]})))
    db.commit()
    db.close()
    body, seen = _ask(monkeypatch, "summary", "Summarize this document", doc_id)
    assert "Revenue grew. [1]" in body and '"route": "brief"' in body and seen == {}
    db = SessionLocal()
    sid = body.split("__SESSION_ID__", 1)[1].split("__SOURCES__", 1)[0]
    saved = db.query(Message).filter(Message.session_id == sid, Message.role == "assistant").first()
    assert saved.mode == "brief" and json.loads(saved.sources)[0]["origin"] == "brief"
    db.close()


# ── M4: entities ──

@pytest.mark.parametrize("span,label,passage,ok", [
    ("NASA", "organization", "NASA said", True),
    ("Federal Reserve Board", "organization", "the Federal Reserve Board said", True),
    ("you", "person", "you must file", False),
    ("The child", "person", "The child lived with the child's parents", False),
    ("Banks", "organization", "Banks tightened. Other banks did too.", False),
    ("individuals", "person", "individuals", False),
    ("$31,500", "money", "", True),
    ("budget", "money", "", False),
    ("June 2009", "date", "", True),
    ("recently", "date", "", False),
])
def test_specific_entities_only(span, label, passage, ok):
    assert entities.is_specific(span, label, passage) is ok


class FakeEntityModel:
    def extract(self, text):
        out = []
        for name, label in (("NASA", "organization"), ("the NASA", "organization"), ("2024", "date")):
            i = text.find(name)
            if i >= 0:
                out.append(entities.Entity(name, label, 0.9, i, i + len(name)))
        return out


def test_entity_index_groups_mentions_with_their_passages():
    idx = entities.build_index(["NASA in 2024.", "Again NASA.", "Nothing here."], [3, 4, 5], FakeEntityModel())
    nasa = next(e for e in idx["entities"] if e["text"] == "NASA")
    assert nasa["mentions"] == 2 and nasa["chunks"] == [0, 1] and nasa["pages"] == [3, 4]
    assert idx["by_label"] == {"organization": 1, "date": 1}


# ── M2: the trained verifier first, the LLM only for what it is unsure about ──

PASSAGE = ("Northwind Analytics reported third-quarter revenue of 48.2 million dollars. "
           "Growth came mainly from the Atlas data platform.")


class FakeVerifier:
    yes_at = 0.96

    """yes for claims about revenue, unsure about Atlas, no otherwise."""

    def judge(self, claim, passages):
        from services.verifier import Verdict, best_sentence

        if "revenue" in claim.lower():
            return Verdict("yes", 0.98, best_sentence(claim, passages[0]))
        if "atlas" in claim.lower():
            return Verdict("partial", 0.5, best_sentence(claim, passages[0]))
        return Verdict("no", 0.98, "")


def _fake_verifier(monkeypatch):
    from services import verifier

    monkeypatch.setattr(verifier, "get_model", lambda: FakeVerifier())


def test_model_verdicts_skip_the_llm_and_unsure_claims_go_to_it(monkeypatch):
    from services import claim_check, structured

    _fake_verifier(monkeypatch)
    asked = []

    def fake_llm(items, passages):
        asked.extend(t for t, _ in items)
        return ["no" if "Berlin" in t else "yes" for t, _ in items]

    monkeypatch.setattr(structured, "llm_verify_statements", fake_llm)
    answer = ("Revenue was 48.2 million dollars [1]. Growth came from the Atlas platform [1]. "
              "The company opened a Berlin office [1]. The document does not mention the headcount.")
    claims = claim_check.check_answer(answer, [{"chunk": PASSAGE}])
    assert claims[0]["text"] == "Revenue was 48.2 million dollars." and claims[0]["evidence_verified"]
    assert asked == ["Growth came from the Atlas platform.", "The company opened a Berlin office."]   # its "no" isn't final
    assert [c["supported"] for c in claims] == ["yes", "yes", "no", "n/a"]
    assert [c["checker"] for c in claims] == ["model", "llm", "llm", "rules"]


def test_unsure_claims_are_not_checked_when_the_llm_is_down(monkeypatch):
    from services import claim_check, structured

    _fake_verifier(monkeypatch)
    monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages: None)
    claims = claim_check.check_answer("Growth came from the Atlas platform [1].", [{"chunk": PASSAGE}])
    assert claims[0]["supported"] == "unverified" and claims[0]["checker"] == "none"


def test_structured_items_use_the_model_then_the_llm(monkeypatch):
    from services import structured

    _fake_verifier(monkeypatch)
    monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages: ["no" if "Berlin" in t else "partial" for t, _ in items])
    labels = structured.verify_statements([("Revenue was 48.2 million", [1]), ("Atlas drove growth", [1]),
                                           ("A Berlin office opened", [1])], [{"chunk": PASSAGE}])
    assert labels == ["yes", "partial", "no"]


def test_claims_are_split_by_sentence_with_their_citations():
    from services.verifier import split_claims

    claims = split_claims("- Revenue was 48.2 million [1][2].\n- The Atlas platform drove it 【3】. Ok.")
    assert claims == [{"text": "Revenue was 48.2 million.", "cited": [1, 2], "negative": False},
                      {"text": "The Atlas platform drove it.", "cited": [3], "negative": False}]   # "Ok." is too short


@pytest.mark.parametrize("q,search", [
    ("Put the three risks in a table", "the three risks"),
    ("Draw a flowchart of the claim process.", "the claim process"),
    ("Show the revenue by quarter as a bar chart.", "the revenue by quarter"),
    ("Visualise the study design", "the study design"),
    ("a table", "a table"),                                  # nothing left: keep the original
])
def test_visual_requests_search_without_layout_words(q, search):
    assert routing.search_text_for_visual(q) == search


def test_fast_answer_ends_cleanly_when_every_model_is_rate_limited(monkeypatch):
    """No dropped connection: the answer ends with a notice and the stream still finishes."""
    import routers.chat as chat
    from services.llm_router import AllProvidersFailed

    def down(messages, temperature):
        raise AllProvidersFailed("all rate-limited")
        yield  # pragma: no cover

    monkeypatch.setattr(chat, "retrieve_hybrid", lambda *a, **k: CHUNKS)
    monkeypatch.setattr(chat, "stream_response", down)
    body = TestClient(app).post("/api/chat/", json={"query": "What was revenue?", "document_id": _doc(), "mode": "rag"},
                                headers=H).text
    assert chat.UNAVAILABLE in body and "__SESSION_ID__" in body


def test_a_confident_no_from_the_small_model_never_removes_a_statement(monkeypatch):
    from services import structured, verifier

    class Rejects:
        yes_at = 0.96

        def judge(self, claim, passages):
            return verifier.Verdict("no", 0.99, "")

    monkeypatch.setattr(verifier, "get_model", lambda: Rejects())
    monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages: ["yes"] * len(items))
    item = [("Growth came mainly from the Atlas data platform.", [1])]
    assert structured.verify_statements(item, [{"chunk": PASSAGE}]) == ["yes"]
    monkeypatch.setattr(structured, "llm_verify_statements", lambda items, passages: None)      # no LLM: not checked, so kept
    assert structured.verify_statements(item * 2, [{"chunk": PASSAGE}]) is None


def test_a_lead_in_line_is_not_a_claim():
    from services.verifier import split_claims

    claims = split_claims("Based on the provided document:\n\n* **Deposit amount:** 4,800 euros [1].\n"
                          "* **Manager:** The document does not say who the manager is.")
    assert [(c["text"], c["negative"]) for c in claims] == [
        ("Deposit amount: 4,800 euros.", False), ("Manager: The document does not say who the manager is.", True)]


def test_saying_that_the_answer_is_not_there_is_not_a_claim():
    from services.graph_agent import REFUSAL_SENTENCE
    from services.language import REFUSAL_HI, REFUSAL_HINGLISH
    from services.verifier import split_claims

    for said in (REFUSAL_SENTENCE, f"**{REFUSAL_SENTENCE}**", REFUSAL_HI, REFUSAL_HINGLISH, "I couldn't find that information in this report."):
        assert [c["negative"] for c in split_claims(said)] == [True], said
    # A fact that comes with it is still checked, in its own sentence or in the same one.
    assert [c["negative"] for c in split_claims(f"{REFUSAL_SENTENCE} The rent is 900 euros a month.")] == [True, False]
    assert [c["negative"] for c in split_claims("I cannot find this information, but the rent is due monthly.")] == [False]


def test_a_statement_without_a_citation_is_not_unsupported_for_that_alone(monkeypatch):
    from services import structured

    seen = []

    def complete(task, messages, **kwargs):
        seen.append(messages[-1]["content"])
        return '{"results": [{"id": 1, "supported": "yes"}, {"id": 2, "supported": "yes"}]}', None

    monkeypatch.setattr(structured, "complete", complete)
    passages = [{"chunk": PASSAGE}]
    structured.llm_verify_statements([("Revenue was 48.2 million", [1]), ("Atlas drove growth", [1])], passages)
    structured.llm_verify_statements([("Revenue was 48.2 million", [1]), ("Atlas drove growth", [])], passages)
    cited, mixed = seen
    # With a citation everywhere the wording is the one DocuMind's published checker scores were measured with.
    assert structured.UNCITED not in cited and "(cites: none)" not in cited
    assert structured.UNCITED in mixed and "2. Atlas drove growth (cites: none)" in mixed


def test_only_a_message_that_asks_two_things_goes_to_the_agent():
    from services.intent import settle

    one = ["Which measure deals with regular safety evaluation and ensuring the system can fail safely?",
           "Why might risk metrics differ between the developer and the deployer of an AI system?", "Who is responsible for repairs and maintenance?"]
    two = ["How much revenue did they make, and how fast did it grow?", "Compare the gold and silver plans.", "What is the notice period? And can it be waived?",
           "किराया कितना है और कब देना होता है?", "rent kitna hai aur kab dena hota hai?"]
    assert [settle("multi_part", t) for t in one] == ["fact"] * 3
    assert [settle("multi_part", t) for t in two] == ["multi_part"] * 5
    assert settle("summary", one[0]) == "summary"


def test_the_model_says_from_which_confidence_its_yes_is_trusted(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from services import verifier

    said = iter([verifier.Verdict("yes", 0.99, "q"), verifier.Verdict("yes", 0.996, "q"), verifier.Verdict("no", 1.0, "")])
    monkeypatch.setattr(verifier, "get_model", lambda: SimpleNamespace(yes_at=0.995, judge=lambda claim, ctx: next(said)))
    got = verifier.verify_items([("a", [1]), ("b", [1]), ("c", [1])], ["passage"])
    assert [v.label if v else None for v in got] == [None, "yes", None]         # unsure or "no": the LLM decides
