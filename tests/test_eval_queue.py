"""The unattended eval queue (evals/queue.py): what counts as done, and one judge for every score."""

from evals import patient
from evals import queue as Q
from evals.consistency.run import _change_number
from services import llm_router


def test_only_the_pinned_judge_scores_an_eval(monkeypatch, tmp_path):
    monkeypatch.setattr(patient, "CACHE", tmp_path / "calls.json")
    both = [llm_router.Candidate("groq", patient.JUDGE), llm_router.Candidate("gemini", "gemini-3.5-flash-lite")]
    monkeypatch.setattr(llm_router, "candidates", lambda role: both)
    asked = []
    monkeypatch.setattr(llm_router, "complete", lambda role, messages, **kw: (asked.append(llm_router.candidates(role)), ("{}", both[0]))[1])
    patient.install(roles=("judge", "answer"))
    llm_router.complete("judge", [{"role": "user", "content": "score this"}])        # called by an eval, not by services/
    llm_router.complete("answer", [{"role": "user", "content": "answer this"}])
    assert asked == [both[:1], both]


def test_a_planted_number_really_changes_and_keeps_its_format():
    assert _change_number("Revenue was 1,200 dollars in total.") == "Revenue was 1,680 dollars in total."
    assert _change_number("It grew 72% last year.") == "It grew 43% last year."
    assert _change_number("The plan started in 2019.") == "The plan started in 2022."


def test_the_queue_remembers_finished_jobs_and_gives_up_on_broken_ones(tmp_path):
    state, (one, two) = Q.State(tmp_path), Q.JOBS[:2]
    state.set(one, "done")
    for _ in range(Q.MAX_CRASHES):
        state.set(two, "crashed", "boom")
    again = Q.State(tmp_path)
    assert again.done(one) and not again.done(two) and again.given_up(two) and "boom" in (tmp_path / "STATUS.md").read_text(encoding="utf-8")


def test_the_red_team_runs_beside_the_judged_evals_and_one_crash_stops_nothing(monkeypatch, tmp_path):
    import sys
    import threading

    import pytest

    both = threading.Barrier(2, timeout=10)                 # breaks unless one job of each lane runs at the same time
    ran = []

    def launch(job, fake, timeout):
        if job.name in ("consistency", "redteam_views"):
            both.wait()
        ran.append(job.name)
        return ("crashed", "boom") if job.name == "consistency" else ("done", "")
    monkeypatch.setattr(Q, "launch", launch)
    monkeypatch.setattr(Q, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(sys, "argv", ["queue", "run", *[j.name for j in Q.JOBS], "--state", str(tmp_path / "state")])
    with pytest.raises(SystemExit) as e:
        Q.main()
    assert e.value.code == 1 and sorted(ran) == sorted(j.name for j in Q.JOBS)


def test_a_gemini_refusal_is_asked_again_soon_not_when_groq_resets(monkeypatch, tmp_path):
    monkeypatch.setattr(patient, "CACHE", tmp_path / "calls.json")
    gemini = llm_router.Candidate("gemini", "gemini-3.5-flash-lite")
    monkeypatch.setattr(llm_router, "candidates", lambda role: [llm_router.Candidate("groq", patient.JUDGE), gemini])
    replies = [llm_router.AllProvidersFailed("busy", 800.0), ("ok", gemini), llm_router.AllProvidersFailed("busy", 800.0), ("ok", gemini)]

    def complete(role, messages, **kw):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    waits = []
    monkeypatch.setattr(llm_router, "complete", complete)
    monkeypatch.setattr(patient.time, "sleep", waits.append)
    patient.install(roles=("judge", "answer"))
    llm_router.complete("answer", [{"role": "user", "content": "x"}])
    llm_router.complete("judge", [{"role": "user", "content": "x"}])             # only Groq may score: it waits for Groq
    assert waits == [35, 801]


def test_evals_leave_a_tenth_of_each_models_limit_to_the_app(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import pytest

    from evals import allowance

    monkeypatch.setattr(allowance, "FILE", tmp_path / "allowance.json")
    groq, gemini = llm_router.Candidate("groq", "g"), llm_router.Candidate("gemini", "m")
    monkeypatch.setattr(llm_router, "candidates", lambda role: [groq, gemini])
    error = []

    def create(**kw):
        if error:
            raise RuntimeError(error[0])
        return SimpleNamespace(usage=SimpleNamespace(total_tokens=90_000))
    monkeypatch.setattr(llm_router, "_client", lambda p, r: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    allowance.install()

    def ask(provider, model):
        llm_router._client(provider, 1).chat.completions.create(model=model, messages=[])
    ask("groq", "g")
    assert llm_router.candidates("answer") == [groq, gemini]
    ask("groq", "g")
    ask("groq", "g")
    assert llm_router.candidates("answer") == [gemini]              # past 90%: the rest is for the app
    for _ in range(450):
        allowance._note("gemini", "m", add=1)
    with pytest.raises(llm_router.AllProvidersFailed) as e:
        llm_router.candidates("answer")
    assert e.value.retry_after_s > 60
    # a refusal says what is really used: 99%, so wait until it has drained to 90% (a tenth of a day, less a bit)
    error.append("429 tokens per day (TPD): Limit 200000, Used 198000, Requested 900")
    with pytest.raises(RuntimeError):
        ask("groq", "g")
    assert 7_700 < allowance.wait_s("groq", "g") < 7_800


def test_the_report_gives_every_score_its_sample_size_and_interval(tmp_path):
    import json

    from evals import report

    lo, hi = report.wilson(29, 29)
    assert 0.87 < lo < 0.89 and hi > 0.999
    state, job = Q.State(tmp_path), next(j for j in Q.JOBS if j.name == "notebook")
    out = tmp_path / "results" / job.writes
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({"totals": {"yes": 27, "partial": 1, "no": 0}, "models": ["groq:openai/gpt-oss-20b"]}), encoding="utf-8")
    state.jobs[job.mark] = {"state": "running"}
    assert "Notebook" not in _report(tmp_path, state)                      # an unfinished eval's old file isn't a result
    state.jobs[job.mark] = {"state": "done", "at": "2026-12-11 06:00 UTC", "code": "abc1234"}
    assert "28 of 28 (100%) | 88% to 100% | gpt-oss-20b | 2026-12-11 | abc1234" in _report(tmp_path, state)


def _report(folder, state):
    import json

    from evals import report

    (folder / "queue.json").write_text(json.dumps(state.jobs), encoding="utf-8")
    return report.markdown(folder)


def test_the_report_rows_name_each_feature_and_its_variant_for_the_benchmarks_page(tmp_path):
    import json

    from evals import report

    state = Q.State(tmp_path)
    for name, data in (("compare_rewritten", {"long_held": {"points": 28, "found": 24, "rows": 23, "invented": 0}, "models": ["gemini:x"]}),
                       ("consistency_heldout", {"documents": 6, "unseeded_findings": 3, "statements": {"planted": 56, "found": 39}})):
        job = next(j for j in Q.JOBS if j.name == name)
        out = tmp_path / "results" / job.writes
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data), encoding="utf-8")
        state.jobs[job.mark] = {"state": "done", "at": "2026-12-15 05:45 UTC", "code": "3c11b27"}
    (tmp_path / "queue.json").write_text(json.dumps(state.jobs), encoding="utf-8")
    rows = json.loads(report.as_json(tmp_path))["rows"]
    found = next(r for r in rows if r["measure"] == "differences found")
    assert (found["feature"], found["variant"], found["k"], found["n"]) == ("Compare", "different documents, long, held out", 24, 28)
    assert 0.68 < found["lo"] < found["hi"] < 0.95 and found["date"] == "2026-12-15" and found["models"] == ["x"]
    unplanted = next(r for r in rows if "count" in r)
    assert (unplanted["feature"], unplanted["variant"], unplanted["count"], unplanted["of"]) == ("Contradiction finder", "unseen documents", 3, 6)
    planted = next(r for r in rows if r["measure"] == "planted contradicting statements found")
    assert planted["variant"] == "unseen documents" and "k" in planted
