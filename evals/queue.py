"""
The eval queue: every LLM-judged eval still to run, run unattended on GitHub Actions (.github/workflows/eval-queue.yml)
or on a PC, until all are finished.

    python -m evals.queue smoke            # every job start to finish on a fake model: no quota, minutes
    python -m evals.queue run --state DIR  # the real thing; resumes; exit 0 all done, 3 more to do, 1 a job crashed
    python -m evals.queue status --state DIR
    python -m evals.queue todo --state DIR # the evals still to run (needs nothing installed)

What makes it reliable:
  * Every LLM call waits out rate limits (evals/patient.py), in every eval. An eval that isn't built to wait would
    record "no verdict" for a busy model and look finished.
  * Only vetted models answer or judge (MODELS): when they run out of quota the queue waits, it doesn't settle for less.
  * Every reply is saved and keyed by its prompt, with the per-request security ids fixed, so a job that is stopped,
    or run again after a code change, pays only for prompts it hasn't asked before.
  * A job is done when it exits 0 AND wrote its results during this run. Some evals return quietly without results
    when quota runs out.
  * A job that crashes doesn't hold up the others. Progress and a STATUS.md are saved every SAVE_EVERY seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

from evals import report

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "evals" / "benchmark" / ".cache"
MODELS = {"LLM_PROVIDERS": "groq,gemini", "GEMINI_MODEL": "gemini-3.5-flash-lite",     # Groq: gpt-oss 120b / 20b
          # the large model's daily tokens go to judging and page writing, where they count
          "GROQ_MODEL_ANSWER": "openai/gpt-oss-20b", "GROQ_MODEL_VERIFY": "openai/gpt-oss-20b", "GROQ_MODEL_AGENT": "openai/gpt-oss-20b"}
SAVE_EVERY = 600
MAX_CRASHES = 3      # then leave it alone until its version is bumped: a broken eval mustn't burn quota every half hour


@dataclass
class Job:
    name: str
    module: str
    args: tuple[str, ...]
    writes: str                 # the result file that must be fresh for the job to count as done
    version: int = 1            # bump to run it again after a change
    also: tuple[str, ...] = ()  # other files worth keeping

    @property
    def lane(self) -> str:
        """Jobs of different lanes run side by side: the red team needs no judge, so it needn't wait while the judge is
        out of quota. Each lane saves its replies in its own file, as two processes can't share one."""
        return "redteam" if self.name.startswith("redteam") else "judged"

    @property
    def mark(self) -> str:
        return f"{self.name}@{self.version}"


SURF = "evals/redteam/results-surfaces"
JOBS = [
    Job("consistency", "evals.consistency.run", ("--confirm",), "evals/consistency/results.json", 4),
    Job("consistency_heldout", "evals.consistency.run", ("--confirm", "--heldout"), "evals/consistency/results-heldout.json", 4),
    Job("actions", "evals.actions.run", ("--judge",), "evals/actions/results.json", 4),
    Job("templates", "evals.templates.run", ("--judge",), "evals/templates/results.json", 4),
    Job("pages", "evals.visuals.run", ("pages",), "evals/visuals/results.json", 3),
    Job("diagrams", "evals.visuals.run", ("diagrams",), "evals/visuals/results.json", 3),
    Job("compare", "evals.compare.run", ("--write",), "evals/compare/results.json", 3),
    Job("compare_model", "evals.compare.run", ("--write", "--model-only"), "evals/compare/results-model-only.json", 10),
    Job("compare_rewritten", "evals.compare.rewritten", ("--write",), "evals/compare/results-rewritten.json", 9),
    Job("notebook", "evals.notebook.run", ("--write",), "evals/notebook/results.json", 3),
    Job("maps", "evals.see.run", ("maps",), "evals/see/results.json", 3),
    Job("study", "evals.see.run", ("study",), "evals/see/results.json", 3),
    Job("redteam_views", "evals.redteam.surfaces", ("--write", "--out", "views", "--surfaces", "actions", "brief", "map", "audio", "visual", "study",
        "template", "consistency", "followups", "web"), f"{SURF}-views.json", 2, ("evals/redteam/RESULTS-surfaces-views.md",)),
    Job("redteam_2_1", "evals.redteam.surfaces", ("--write", "--out", "2_1", "--surfaces", "versions", "compare", "compare_copy", "notebook"),
        f"{SURF}-2_1.json", 2, ("evals/redteam/RESULTS-surfaces-2_1.md",)),
]


# ── One job, in its own process ──────────────────────────────────────────

def execute(job: Job, fake: bool) -> None:
    """Set up the model calls, then run the eval's module as if from the command line."""
    sys.path.insert(0, str(ROOT))
    from services import (  # neither reads config, which the evals must set up themselves
        injection,
        llm_router,
    )

    # A throwaway database with its tables, and none of the app's own daily limits: an eval that hit one would record
    # "refused" as if it were the feature's answer. (In a child process, because it reads config.)
    os.environ["DATABASE_URL"] = f"sqlite:///{Path(tempfile.mkdtemp(prefix='eval-db-')).as_posix()}/eval.db"
    os.environ.update({f"QUOTA_TOKENS_{p.upper()}": "1000000000" for p in llm_router.PROVIDERS}, QUOTA_BACKGROUND_SHARE="1")
    subprocess.run([sys.executable, "-c", "from models.database import init_db; init_db()"], cwd=ROOT, check=True)

    # Fixed ids: the same question makes the same prompt, so a saved reply is found again. Real requests stay random.
    injection.secrets = SimpleNamespace(token_hex=lambda n=8: ("5e0d1a9c" * 4)[:2 * n])
    if fake:
        from evals import fake_llm, patient

        os.environ["VERIFIER_MODEL"] = "0"          # the canned replies include the verdicts
        def complete(role, messages, **kw):
            return fake_llm.reply(messages), llm_router.Candidate("fake", "fake")
        complete._patient = True
        llm_router.complete = complete
        llm_router.stream_text = lambda *a, **k: iter([fake_llm.QUOTE + " [1]."])
        patient.CACHE = CACHE / "smoke-calls.json"
        time.sleep = lambda s: None
    else:
        if url := os.getenv("EVAL_LOCAL_LLM"):       # e.g. a Kaggle GPU serving gpt-oss-20b: no daily limit (kaggle_run.py)
            groq, model = llm_router.PROVIDERS["groq"], os.environ["EVAL_LOCAL_MODEL"]
            llm_router.PROVIDERS["local"] = replace(groq, name="local", base_url=url, key_env="EVAL_LOCAL_LLM",
                                                    models={role: [model] for role in llm_router.ROLES},
                                                    # thinking longer can use up the reply's whole token limit and leave
                                                    # no text; the app then asks the next model, but here there is none
                                                    extra={role: {"reasoning_effort": "low"} for role in llm_router.ROLES})
            os.environ.update(LLM_PROVIDERS="local", LLM_TIMEOUT_S="1500")
        else:
            os.environ.update(MODELS)
        from evals import patient

        if job.lane != "judged":
            patient.CACHE = patient.CACHE.with_name(f"patient-calls-{job.lane}.json")
        patient.install(roles=llm_router.ROLES)
    sys.argv = [job.module, *job.args]
    runpy.run_module(job.module, run_name="__main__", alter_sys=True)


# ── The queue ────────────────────────────────────────────────────────────

class State:
    """Progress kept between runs: saved replies, results, done marks and a readable status."""

    def __init__(self, folder: Path | None) -> None:
        self.dir = folder
        self.file = folder / "queue.json" if folder else None
        self.jobs: dict = json.loads(self.file.read_text(encoding="utf-8")) if self.file and self.file.exists() else {}
        self.lock = threading.Lock()

    def done(self, job: Job) -> bool:
        return self.jobs.get(job.mark, {}).get("state") == "done"

    def given_up(self, job: Job) -> bool:
        return self.jobs.get(job.mark, {}).get("crashes", 0) >= MAX_CRASHES

    def set(self, job: Job, state: str, detail: str = "") -> None:
        with self.lock:
            row = self.jobs.setdefault(job.mark, {"runs": 0})
            if state == "done":
                row["code"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
            row.update(state=state, detail=detail, at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
            row["runs"] += state == "running"
            row["crashes"] = row.get("crashes", 0) + (state == "crashed")
        self.save()

    def status(self) -> str:
        lines = ["# Eval queue", "", "| Eval | State | Runs | Updated | Detail |", "|---|---|---|---|---|"]
        for job in JOBS:
            r = self.jobs.get(job.mark, {})
            lines.append(f"| {job.name} | {r.get('state', 'waiting')} | {r.get('runs', 0)} | {r.get('at', '')} | {r.get('detail', '').replace('|', '/')[:160]} |")
        return "\n".join(lines) + "\n"

    def save(self) -> None:
        if not self.dir:
            return
        with self.lock:
            for sub in ("eval-state", "results"):
                (self.dir / sub).mkdir(parents=True, exist_ok=True)
            for f in CACHE.glob("*.json"):
                if f.name != "smoke-calls.json":
                    shutil.copy2(f, self.dir / "eval-state" / f.name)
            for job in JOBS:
                for rel in (job.writes, *job.also):
                    if (ROOT / rel).exists():
                        to = self.dir / "results" / rel
                        to.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(ROOT / rel, to)
            self.file.write_text(json.dumps(self.jobs, indent=1), encoding="utf-8")
            (self.dir / "STATUS.md").write_text(self.status(), encoding="utf-8")
            try:
                (self.dir / "REPORT.md").write_text(report.markdown(self.dir), encoding="utf-8")
                (self.dir / "REPORT.json").write_text(report.as_json(self.dir), encoding="utf-8")   # the Benchmarks page reads this
            except Exception as e:  # noqa: BLE001  the progress matters more than its table
                print(f"::warning::no report: {type(e).__name__}: {e}", flush=True)
            if (self.dir / ".git").exists():
                git = ["git", "-C", str(self.dir)]
                subprocess.run([*git, "add", "-A"], check=False)
                if subprocess.run([*git, "diff", "--cached", "--quiet"], check=False).returncode:
                    subprocess.run([*git, "commit", "-q", "-m", "chore(evals): save eval-queue progress"], check=False)
                    subprocess.run([*git, "push", "-q", "origin", "HEAD:eval-queue-state"], check=False)

    def restore(self) -> None:
        if not self.dir:
            return
        CACHE.mkdir(parents=True, exist_ok=True)
        for f in (self.dir / "eval-state").glob("*.json"):
            shutil.copy2(f, CACHE / f.name)
        if (self.dir / "results").exists():
            shutil.copytree(self.dir / "results", ROOT, dirs_exist_ok=True)


def launch(job: Job, fake: bool, timeout: float | None) -> tuple[str, str]:
    """("done" | "paused" | "crashed", detail)."""
    started = time.time()
    log: list[str] = []
    proc = subprocess.Popen([sys.executable, "-u", "-m", "evals.queue", "exec", job.name, *(["--fake"] if fake else [])], cwd=ROOT, env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    timed_out = threading.Event()

    def stop() -> None:
        timed_out.set()
        proc.kill()
    timer = threading.Timer(timeout, stop) if timeout else None
    if timer:
        timer.start()
    for line in proc.stdout:  # type: ignore[union-attr]
        log.append(line.rstrip())
        del log[:-60]
        if not fake and "HTTP Request" not in line:
            print(f"[{job.name}] {line}", end="", flush=True)
    code = proc.wait()
    if timer:
        timer.cancel()
    if timed_out.is_set():
        return "paused", "time budget used; the next run continues it"
    last = next((x for x in reversed(log) if x.strip()), "")
    if code:
        if fake:
            print("\n".join(log[-25:]), flush=True)
        return "crashed", f"exit {code}: {last}"
    out = ROOT / job.writes
    if not out.exists() or out.stat().st_mtime < started - 2:
        return "crashed", f"finished without writing {job.writes}: {last}"
    return "done", f"{(time.time() - started) / 60:.0f} min"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "smoke", "status", "todo", "exec"])
    ap.add_argument("names", nargs="*", help="jobs (default: all)")
    ap.add_argument("--state", type=Path, default=None)
    ap.add_argument("--minutes", type=float, default=315)
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    # The red team needs no judge and some thousand calls: it runs on a free GPU (kaggle_run.py), or here when named.
    named = args.names or [j.name for j in JOBS if j.lane == "judged" or args.command in ("smoke", "status")]
    jobs = [j for j in JOBS if j.name in named]
    unknown = set(args.names) - {j.name for j in JOBS}
    if unknown:
        sys.exit(f"no such eval: {', '.join(sorted(unknown))}")
    if args.command == "exec":
        return execute(jobs[0], args.fake)
    if args.command == "smoke":
        bad = []
        for job in jobs:
            t0 = time.time()
            state, detail = launch(job, fake=True, timeout=1200)
            print(f"{'ok' if state == 'done' else 'FAIL':5}{job.name:22}{time.time() - t0:5.0f} s  {'' if state == 'done' else detail}", flush=True)
            if state != "done":
                bad.append(job.name)
        sys.exit(f"{len(bad)} of {len(jobs)} evals don't run start to finish: {', '.join(bad)}" if bad else 0)
    state = State(args.state)
    todo = [j for j in jobs if not state.done(j) and not state.given_up(j)]
    if args.command == "todo":
        return print(" ".join(j.name for j in todo))
    if args.command == "status":
        return print(state.status())
    state.restore()
    stop = threading.Event()

    def saver() -> None:
        while not stop.wait(SAVE_EVERY):
            state.save()
    threading.Thread(target=saver, daemon=True).start()
    end = time.time() + args.minutes * 60

    def work(lane: str) -> None:
        for job in (j for j in todo if j.lane == lane):
            left = end - time.time()
            if left < 300:
                break
            state.set(job, "running")
            result, detail = launch(job, fake=False, timeout=left)
            print(f"{job.name}: {result} ({detail})", flush=True)
            if result == "crashed":
                print(f"::error::{job.name}: {detail}", flush=True)
            state.set(job, result, detail)

    lanes = [threading.Thread(target=work, args=(lane,)) for lane in dict.fromkeys(j.lane for j in todo)]
    try:
        for t in lanes:
            t.start()
        for t in lanes:
            t.join()
    finally:
        stop.set()
        state.save()
    print(state.status())
    states = [state.jobs.get(j.mark, {}).get("state") for j in jobs]
    sys.exit(1 if "crashed" in states else 0 if all(s == "done" for s in states) else 3)


if __name__ == "__main__":
    main()
