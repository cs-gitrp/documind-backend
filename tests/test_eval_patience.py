"""evals/patient.py: long evals wait out rate limits and remember replies (resumable on GitHub Actions)."""

from types import SimpleNamespace

from evals import patient
from services import llm_router


def test_judge_calls_wait_for_quota_then_are_served_from_the_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(patient, "CACHE", tmp_path / "calls.json")
    calls, slept = [], []

    def flaky(role, messages, **kw):
        calls.append(role)
        if len(calls) == 1:
            raise llm_router.AllProvidersFailed("rate-limited")
        return "yes", SimpleNamespace(provider="groq", model="openai/gpt-oss-120b")
    monkeypatch.setattr(llm_router, "complete", flaky)
    monkeypatch.setattr(patient.time, "sleep", slept.append)
    patient.install()
    msgs = [{"role": "user", "content": "is it supported?"}]
    assert llm_router.complete("judge", msgs)[0] == "yes" and slept == [60] and len(calls) == 2   # waited, then got it
    assert llm_router.complete("judge", msgs)[0] == "yes" and len(calls) == 2                     # second time: cache
    assert (tmp_path / "calls.json").exists()
    assert llm_router.complete("answer", msgs)[0] == "yes" and len(calls) == 3                    # other roles untouched
