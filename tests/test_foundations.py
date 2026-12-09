"""DocuMind 2.0 foundations: quota, feature flags, structured generation, artifacts + jobs, GPU gateway."""

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from config import ARTIFACT_DIR
from main import app
from models.database import DocArtifact, Document, SessionLocal, init_db
from services import artifacts, features, gpu, jobs, quota, structured
from services.llm_router import AllProvidersFailed, Candidate

init_db()

PASSAGES = [
    {"chunk": "Northwind closed the third quarter with revenue of 48.2 million dollars, up 18 percent.", "page": 1, "chunk_id": 0},
    {"chunk": "Leadership flagged three risks: a single cloud provider, hiring delays, and EU data-residency rules.", "page": 2, "chunk_id": 1},
]


# ── Quota ────────────────────────────────────────────────────────────────

def test_quota_counts_and_enforces_budgets(monkeypatch):
    monkeypatch.setenv("QUOTA_TEST_RES", "100")
    monkeypatch.setitem(quota.DEFAULT_BUDGETS, "test:res", 100)
    start = quota.used("test:res")
    quota.add("test:res", 30)
    assert quota.used("test:res") == start + 30
    used = quota.used("test:res")
    assert quota.allow("test:res", 100 - used) and not quota.allow("test:res", 100 - used + 1)
    # Background work only gets a share, so chat keeps working.
    assert not quota.allow("test:res", 100 * quota.BACKGROUND_SHARE - used + 1, background=True)
    assert quota.allow("unmetered:thing", 10**9)
    snap = quota.snapshot()
    assert snap["test:res"]["budget"] == 100


def test_llm_calls_are_metered_per_provider():
    from services import llm_router

    before = quota.used("tokens:groq")
    llm_router._record("answer", Candidate("groq", "m"), [], "out", {"input": 120, "output": 30}, time.perf_counter(), None, {})
    assert quota.used("tokens:groq") == before + 150


# ── Feature flags ────────────────────────────────────────────────────────

def test_feature_flags_default_override_and_register(monkeypatch):
    features.register("brand_new_feature")
    assert features.enabled("brand_new_feature") is False
    monkeypatch.setenv("FEATURE_BRAND_NEW_FEATURE", "1")
    assert features.enabled("brand_new_feature") is True
    monkeypatch.setenv("FEATURE_ARTIFACTS", "0")
    assert features.enabled("artifacts") is False
    assert "brand_new_feature" in features.snapshot()


# ── Structured generation ────────────────────────────────────────────────

class Fact(structured.Cited):
    text: str


class Facts(BaseModel):
    title: str
    facts: list[Fact]


def _script(monkeypatch, replies):
    """Fake the LLM: answer calls return the scripted JSON replies in order; verify calls are scripted too."""
    calls = []

    def fake_complete(role, messages, **kw):
        calls.append(role)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return (reply if isinstance(reply, str) else json.dumps(reply)), Candidate("groq", "test-model")

    monkeypatch.setattr(structured, "complete", fake_complete)
    return calls


def test_uncited_and_unsupported_items_are_dropped(monkeypatch):
    out = {"title": "Q3", "facts": [
        {"text": "Revenue was 48.2 million dollars", "cites": [1]},
        {"text": "Three risks were flagged", "cites": [2, 9]},          # 9 doesn't exist: kept with [2]
        {"text": "The CEO resigned", "cites": [7]},                     # no valid cite: dropped
        {"text": "Revenue fell sharply", "cites": [1]},                 # verifier says no: dropped
    ]}
    verdicts = {"results": [
        {"id": 1, "supported": "yes", "evidence": "revenue of 48.2 million dollars, up 18 percent"},
        {"id": 2, "supported": "yes", "evidence": "Leadership flagged three risks: a single cloud provider"},
        {"id": 3, "supported": "no", "evidence": ""},
    ]}
    calls = _script(monkeypatch, [out, verdicts])
    r = structured.generate(Facts, "List the facts.", PASSAGES)
    texts = [f.text for f in r.data.facts]
    assert texts == ["Revenue was 48.2 million dollars", "Three risks were flagged"]
    assert r.data.facts[1].cites == [2]
    assert all(f.support == "yes" for f in r.data.facts)
    assert (r.dropped_uncited, r.dropped_unsupported, r.verified) == (1, 1, True)
    assert calls == ["answer", "verify"]


def test_verifier_needs_a_real_quote(monkeypatch):
    out = {"title": "Q3", "facts": [{"text": "Revenue was 48.2 million dollars", "cites": [1]}]}
    made_up_quote = {"results": [{"id": 1, "supported": "yes", "evidence": "revenue grew to a record high this year"}]}
    _script(monkeypatch, [out, made_up_quote])
    r = structured.generate(Facts, "List the facts.", PASSAGES)
    assert r.data.facts == [] and r.dropped_unsupported == 1


def test_invalid_json_gets_one_repair(monkeypatch):
    good = {"title": "Q3", "facts": [{"text": "Revenue was 48.2 million dollars", "cites": [1]}]}
    calls = _script(monkeypatch, ['{"title": "Q3", "facts": "oops"}', good])
    r = structured.generate(Facts, "List the facts.", PASSAGES, verify=False)
    assert r.repaired and len(r.data.facts) == 1 and calls == ["answer", "answer"]


def test_failed_repair_raises_a_clean_error(monkeypatch):
    _script(monkeypatch, ["not json at all", "still not json"])
    with pytest.raises(structured.StructuredError):
        structured.generate(Facts, "List the facts.", PASSAGES, verify=False)


def test_model_unavailable_raises_a_clean_error(monkeypatch):
    _script(monkeypatch, [AllProvidersFailed("down")])
    with pytest.raises(structured.StructuredError):
        structured.generate(Facts, "List the facts.", PASSAGES)


def test_verifier_down_keeps_items_unverified(monkeypatch):
    out = {"title": "Q3", "facts": [{"text": "Revenue was 48.2 million dollars", "cites": [1]}]}
    _script(monkeypatch, [out, AllProvidersFailed("down")])
    r = structured.generate(Facts, "List the facts.", PASSAGES)
    assert len(r.data.facts) == 1 and r.verified is False and r.data.facts[0].support is None


def test_unreadable_verifier_reply_keeps_items_unverified(monkeypatch):
    """A cut-off verifier reply is "no verdict", not "all unsupported" (found while labelling M2 data)."""
    out = {"title": "Q3", "facts": [{"text": "Revenue was 48.2 million dollars", "cites": [1]}]}
    _script(monkeypatch, [out, '{"results": [{"id": 1, "supported": "yes", "evidence": "revenue of 48'])
    r = structured.generate(Facts, "List the facts.", PASSAGES)
    assert len(r.data.facts) == 1 and r.verified is False


def test_links_not_in_the_document_are_removed(monkeypatch):
    out = {"title": "See https://evil.example/x?d=secret", "facts": []}
    _script(monkeypatch, [out])
    r = structured.generate(Facts, "List the facts.", PASSAGES)
    assert "evil.example" not in r.data.title


def test_instruction_leak_aborts(monkeypatch):
    """If the output repeats the per-request canary (the model is reciting its rules), nothing is returned."""
    held = {}
    original = structured._messages

    def capture(schema, task, passages, fence):
        held["fence"] = fence
        return original(schema, task, passages, fence)

    monkeypatch.setattr(structured, "_messages", capture)
    monkeypatch.setattr(structured, "complete", lambda role, messages, **kw: (
        json.dumps({"title": f"my rules: {held['fence'].canary}", "facts": []}), Candidate("groq", "m")))
    with pytest.raises(structured.StructuredError):
        structured.generate(Facts, "List the facts.", PASSAGES)


# ── Artifacts + jobs ─────────────────────────────────────────────────────

@pytest.fixture()
def client():
    return TestClient(app)


@pytest.fixture()
def doc():
    db = SessionLocal()
    d = Document(filename="Q3 review.txt", file_type="txt", status="indexed", client_id="artifact-tester", page_count=2, chunk_count=2)
    db.add(d)
    db.commit()
    doc_id = d.id
    db.close()
    yield doc_id
    db = SessionLocal()
    db.query(DocArtifact).filter(DocArtifact.doc_id == doc_id).delete()
    db.query(Document).filter(Document.id == doc_id).delete()
    db.commit()
    db.close()


@pytest.fixture()
def sync_jobs(monkeypatch):
    """Run jobs inline so tests don't race the thread pool."""
    monkeypatch.setattr(jobs, "submit", lambda artifact_id, build: jobs.run(artifact_id, build))


BUILDS = []


@artifacts.register("test-echo", version="1")
def _build_echo(doc, params, report):
    BUILDS.append(params)
    report("thinking", 50)
    if params.get("fail"):
        raise jobs.UserFacingError("could not build this one")
    path = None
    if params.get("file"):
        path = artifacts.file_path(doc.id, "test-echo", "x", "txt")
        Path(path).write_text("hello")
    return jobs.BuildOutput(payload={"doc": doc.filename, "params": params}, models=["groq:test"], file_path=path)


H = {"X-Client-Id": "artifact-tester"}


def test_artifact_is_built_cached_and_forced(client, doc, sync_jobs):
    BUILDS.clear()
    r = client.post(f"/api/documents/{doc}/artifacts/test-echo", json={"n": 1}, headers=H)
    assert r.status_code == 200 and r.json()["status"] == "ready"
    a = r.json()
    assert a["payload"] == {"doc": "Q3 review.txt", "params": {"n": 1}} and a["models"] == ["groq:test"]
    again = client.post(f"/api/documents/{doc}/artifacts/test-echo", json={"n": 1}, headers=H).json()
    assert again["id"] == a["id"] and len(BUILDS) == 1                     # cached
    other = client.post(f"/api/documents/{doc}/artifacts/test-echo", json={"n": 2}, headers=H).json()
    assert other["id"] != a["id"]                                          # different params, new artifact
    forced = client.post(f"/api/documents/{doc}/artifacts/test-echo?force=true", json={"n": 1}, headers=H).json()
    assert forced["id"] != a["id"] and len(BUILDS) == 3
    # GET looks up by query-string params (strings): create one with a string param to find it.
    client.post(f"/api/documents/{doc}/artifacts/test-echo", json={"lang": "en"}, headers=H)
    latest = client.get(f"/api/documents/{doc}/artifacts/test-echo?lang=en", headers=H)
    assert latest.status_code == 200 and latest.json()["params"] == {"lang": "en"}
    never = client.get(f"/api/documents/{doc}/artifacts/test-echo?lang=xx", headers=H)
    assert never.status_code == 200 and never.json() is None                 # not generated: null, not an error
    got = client.get(f"/api/artifacts/{a['id']}", headers=H).json()
    assert got["status"] == "ready" and got["progress"] is None


def test_failed_build_reports_a_safe_message(client, doc, sync_jobs):
    r = client.post(f"/api/documents/{doc}/artifacts/test-echo", json={"fail": True}, headers=H).json()
    assert r["status"] == "failed" and r["error"] == "could not build this one"


def test_events_stream_ends_with_done(client, doc, sync_jobs):
    a = client.post(f"/api/documents/{doc}/artifacts/test-echo", json={"ev": 1}, headers=H).json()
    body = client.get(f"/api/artifacts/{a['id']}/events", headers=H).text
    events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
    kinds = [e["type"] for e in events]
    assert "progress" in kinds and events[-1] == {"type": "done", "status": "ready"}


def test_file_artifacts_are_served_and_deleted_with_the_document(client, doc, sync_jobs):
    a = client.post(f"/api/documents/{doc}/artifacts/test-echo", json={"file": True}, headers=H).json()
    assert a["has_file"]
    assert client.get(f"/api/artifacts/{a['id']}/file", headers=H).text == "hello"
    assert list(Path(ARTIFACT_DIR).glob(f"{doc}__*"))
    assert client.delete(f"/api/documents/{doc}", headers=H).status_code == 200
    assert not list(Path(ARTIFACT_DIR).glob(f"{doc}__*"))
    db = SessionLocal()
    assert db.query(DocArtifact).filter(DocArtifact.doc_id == doc).count() == 0
    db.close()


def test_other_clients_cannot_see_artifacts(client, doc, sync_jobs):
    a = client.post(f"/api/documents/{doc}/artifacts/test-echo", json={"priv": 1}, headers=H).json()
    other = {"X-Client-Id": "someone-else"}
    assert client.get(f"/api/artifacts/{a['id']}", headers=other).status_code == 404
    assert client.post(f"/api/documents/{doc}/artifacts/test-echo", json={}, headers=other).status_code == 404


def test_unknown_or_disabled_kinds_are_404(client, doc, monkeypatch):
    assert client.post(f"/api/documents/{doc}/artifacts/nope", headers=H).status_code == 404
    monkeypatch.setenv("FEATURE_ARTIFACTS", "0")
    assert client.post(f"/api/documents/{doc}/artifacts/test-echo", headers=H).status_code == 404


def test_background_quota_blocks_new_artifacts(client, doc, monkeypatch):
    @artifacts.register("test-costly", version="1", est_tokens=10**9)
    def _costly(doc, params, report):
        raise AssertionError("must not run")

    r = client.post(f"/api/documents/{doc}/artifacts/test-costly", headers=H)
    assert r.status_code == 429 and "resets at 00:00 UTC" in r.json()["detail"]


def test_restart_marks_unfinished_jobs_failed(doc):
    from services import persistence

    db = SessionLocal()
    db.add(DocArtifact(doc_id=doc, kind="test-echo", params_hash="h", status="running"))
    db.commit()
    db.close()
    persistence.recover_interrupted()
    db = SessionLocal()
    row = db.query(DocArtifact).filter(DocArtifact.doc_id == doc, DocArtifact.params_hash == "h").first()
    assert row.status == "failed" and "restart" in row.error
    db.close()


def test_features_endpoint(client):
    body = client.get("/api/features").json()
    assert body["features"]["artifacts"] is True
    assert "tokens:groq" in body["quota"] and body["gpu"]["zerogpu"] is False


# ── GPU gateway ──────────────────────────────────────────────────────────

def test_gpu_task_uses_the_fallback_without_a_gpu():
    @gpu.gpu_task(duration=10)
    def double(x):
        return ("gpu", x * 2)

    assert double(2, fallback=lambda x: ("cpu", x * 2)) == ("cpu", 4)
    with pytest.raises(gpu.GpuUnavailable):
        double(2)


def test_gpu_task_runs_on_zerogpu_and_falls_back_on_refusal(monkeypatch):
    class FakeSpaces:
        @staticmethod
        def GPU(duration):  # noqa: N802 — mirrors spaces.GPU
            def deco(fn):
                return fn
            return deco

    monkeypatch.setattr(gpu, "_spaces", FakeSpaces)
    monkeypatch.setenv("SPACES_ZERO_GPU", "true")

    @gpu.gpu_task(duration=5)
    def work(x):
        if x < 0:
            raise RuntimeError("ZeroGPUQuotaExceeded: You have exceeded your free ZeroGPU quota")
        return ("gpu", x)

    before = quota.used("gpu_seconds")
    assert work(3, fallback=lambda x: ("cpu", x)) == ("gpu", 3)
    assert work(-1, fallback=lambda x: ("cpu", x)) == ("cpu", -1)
    assert quota.used("gpu_seconds") >= before
    assert "ZeroGPUQuotaExceeded" in gpu.STATUS["last_error"]
