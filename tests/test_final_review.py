"""What the two reviews of 11 Dec found: answers thrown away as "not found", dates missed, searches that lost their subject."""

import pytest

from services import date_passages as D
from services import web_lookup as W


@pytest.mark.parametrize("answer", [
    "Your rent is $4,650 a month [1], but the lease doesn't say how to pay it.",
    "No. The policy document does not cover flood damage [1].",
    "The report does not include Q4 figures [2].",
    "There is no data retention limit for logs [2].",
    "The files do not contain personal data [3].",
    "किराया 4650 रुपये है [1]। मुझे यह जानकारी दिए गए दस्तावेज़ में नहीं मिली।",
])
def test_an_answer_that_cites_something_is_never_nothing(answer):
    assert not W.found_nothing("What does it say?", answer)


@pytest.mark.parametrize("answer", [
    "I cannot find this information in the provided document.",
    "The documents do not mention a Wi-Fi password [1][2].",
    "The provided documents don't say who wrote it. There is no information about the author [3].",
    "मुझे यह जानकारी दिए गए दस्तावेज़ में नहीं मिली।",
])
def test_an_answer_that_only_says_it_is_missing_is_nothing(answer):
    assert W.found_nothing("Who wrote it?", answer)


def test_the_missing_part_keeps_what_it_is_about():
    q = "When was Northwind founded, and who is the CEO?"
    ask, search, partial = W.narrow(q, "s", "Northwind was founded in 1998 [1]. The document does not mention who the CEO is.")
    assert search == "who is the CEO Northwind" and partial and "Answer only this part" in ask
    q = "what does the lease cost and what is the notice period?"
    assert W.narrow(q, "whole", "The lease costs $4,650 [1]. The document does not mention the notice period.")[1:] == ("what is the notice period", True)


def test_a_lead_in_is_not_a_claim():
    from services.verifier import split_claims

    said = "Based on the provided document:\n\n* **Deposit:** The tenants pay a deposit of 1,670 pounds [1].\n* **Move cost:** The document does not say."
    assert [c["text"] for c in split_claims(said)] == ["Deposit: The tenants pay a deposit of 1,670 pounds.", "Move cost: The document does not say."]


@pytest.mark.parametrize("question, months", [
    ("Deadlines from December to March?", {12, 1, 2, 3}),
    ("What is due between November and February?", {11, 12, 1, 2}),
    ("Deadlines 3 March - 4 May", {3, 4, 5}),
    ("Deadlines in December and January", {12, 1}),
    ("Anything due in May?", {5}),
])
def test_a_range_of_months_includes_the_ones_between(question, months):
    assert D.months_asked(question) == months


@pytest.mark.parametrize("question, mine", [
    ("When is the US tax filing deadline?", False),
    ("What's upcoming in AI regulation?", False),
    ("What does the upcoming Windows release change?", False),
    ("What's coming up?", True),
    ("What are my upcoming deadlines?", True),
    ("What deadlines do we have?", True),
])
def test_only_the_persons_own_dates_keep_the_web_out(question, mine):
    assert D.personal(question) is mine


def test_pairing_an_extension_brings_its_pages_along():
    from fastapi.testclient import TestClient

    from main import app
    from models.database import Document, SessionLocal, init_db
    from services import pairing

    init_db()

    def add(doc_id, owner):
        db = SessionLocal()
        db.add(Document(id=doc_id, filename=doc_id, file_type="txt", file_size=1, status="indexed", client_id=owner))
        db.commit()
        db.close()

    def owner(doc_id):
        db = SessionLocal()
        try:
            return db.get(Document, doc_id).client_id
        finally:
            db.close()

    add("pair-a", "ext-own")
    add("pair-b", "ext-other")
    client = TestClient(app)
    code, _ = pairing.start("the-web-app")
    r = client.post("/api/pair/claim", json={"code": code, "library": "ext-own"})
    assert r.json()["client_id"] == "the-web-app" and owner("pair-a") == "the-web-app"
    code, _ = pairing.start("the-web-app")
    client.post("/api/pair/claim", json={"code": code}, headers={"X-Client-Id": "ext-other"})      # already paired: left alone
    assert owner("pair-b") == "ext-other"


def test_the_bot_prefers_your_own_documents():
    from models.database import Document, SessionLocal, init_db
    from services import telegram

    init_db()
    from services.demo import DEMO_CLIENT

    db = SessionLocal()
    db.add(Document(id="tg-demo", filename="Sample", file_type="txt", file_size=1, status="indexed", client_id=DEMO_CLIENT))
    db.commit()
    assert "tg-demo" in [d.id for d in telegram._ready_docs("tg-person")]
    db.add(Document(id="tg-own", filename="Mine", file_type="txt", file_size=1, status="indexed", client_id="tg-person"))
    db.commit()
    assert [d.id for d in telegram._ready_docs("tg-person")] == ["tg-own"]
    for i in ("tg-demo", "tg-own"):
        db.delete(db.get(Document, i))
    db.commit()
    db.close()
