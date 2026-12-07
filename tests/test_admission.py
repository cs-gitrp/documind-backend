"""Load shedding (services/admission.py): a bounded number of answers at once, a fast 503 past it."""

import threading

import pytest
from fastapi import HTTPException

from services import admission


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from main import app
    from models.database import init_db

    init_db()                                            # tables only; no app startup (the MCP manager starts once per process)
    return TestClient(app)


@pytest.fixture
def two_slots(monkeypatch):
    monkeypatch.setattr(admission, "_slots", threading.BoundedSemaphore(2))
    monkeypatch.setattr(admission, "WAIT_S", 0.2)
    monkeypatch.setattr(admission, "STATS", {"in_use": 0, "max": 2, "turned_away": 0})


def test_past_the_cap_a_question_is_turned_away_fast_with_retry_after(two_slots):
    a, b = admission.enter(), admission.enter()
    with pytest.raises(HTTPException) as e:
        admission.enter()
    assert e.value.status_code == 503 and e.value.headers["Retry-After"] == "5" and "busy" in e.value.detail
    assert admission.status() == {"in_use": 2, "max": 2, "turned_away": 1}
    a()
    admission.enter()()                                  # a freed slot is usable again
    b()
    assert admission.status()["in_use"] == 0


def test_releasing_twice_frees_one_slot_only(two_slots):
    r = admission.enter()
    r()
    r()
    assert admission.status()["in_use"] == 0
    admission.enter(), admission.enter()                 # still exactly two slots
    with pytest.raises(HTTPException):
        admission.enter()


@pytest.mark.anyio
async def test_the_slot_is_freed_when_the_stream_ends_or_the_visitor_leaves(two_slots):
    async def body():
        for i in range(5):
            yield f"part {i}"

    r = admission.enter()
    stream = admission.release_after(body(), r)
    assert [c async for c in stream] == [f"part {i}" for i in range(5)]
    assert admission.status()["in_use"] == 0

    r = admission.enter()
    stream = admission.release_after(body(), r)
    assert await stream.__anext__() == "part 0"
    await stream.aclose()                                # the browser went away mid-answer
    assert admission.status()["in_use"] == 0


def test_a_busy_server_answers_503_through_the_api(two_slots, client, monkeypatch):
    held = [admission.enter(), admission.enter()]
    r = client.post("/api/chat/", json={"query": "hi", "document_id": "x", "mode": "rag"}, headers={"X-Client-Id": "c"})
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
    for h in held:
        h()
    r = client.post("/api/chat/", json={"query": "hi", "document_id": "missing", "mode": "rag"}, headers={"X-Client-Id": "c"})
    assert r.status_code == 404                          # admitted again; the slot was released on the error
    assert admission.status()["in_use"] == 0
