"""
routers/eval.py — DocuMind v2

Exposes the eval pipeline via FastAPI endpoints so the frontend
(and your resume demo) can trigger + display eval results without SSH.

Endpoints:
  POST /api/eval/golden-set          — generate/regenerate golden set
  POST /api/eval/run                 — run full retrieval + faithfulness eval
  GET  /api/eval/results/{doc_id}    — fetch last saved results
  GET  /api/eval/golden-set/{doc_id} — fetch golden set questions
  GET  /api/eval/benchmark           — retrieval ablation results + questions
"""

import hmac
import json
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException
from pydantic import BaseModel

from evals.eval_pipeline import (
    generate_golden_set,
    run_full_eval,
)
from services import features

router = APIRouter(prefix="/api/eval", tags=["eval"])
features.register("models_page", default=True)          # M5: the web app shows the Models page only when on
features.register("live_eval", default=True)            # R4: the Quality page shows the live trend only when on

GOLDEN_DIR  = "evals/golden"
RESULTS_DIR = "evals/results"
os.makedirs(GOLDEN_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


class GoldenSetRequest(BaseModel):
    doc_id:      str
    n_questions: int = 20
    regenerate:  bool = False


class EvalRequest(BaseModel):
    doc_id:      str
    top_k:       int  = 5
    n_questions: int  = 20
    run_faithfulness: bool = True  # set False for faster retrieval-only runs


def require_admin(authorization: str | None = Header(None)) -> None:
    """Evaluation runs spend LLM quota and CPU: operator only (Authorization: Bearer <ADMIN_TOKEN>).
    With no ADMIN_TOKEN set they're switched off."""
    expected = os.getenv("ADMIN_TOKEN", "").strip()
    if not expected:
        raise HTTPException(403, "Evaluation runs are turned off on this server.")
    given = (authorization or "").removeprefix("Bearer ").strip()
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(403, "Not allowed.")


def _doc_file(folder: str, doc_id: str) -> str:
    """The per-document file, for a well-formed document id only (it becomes part of a path)."""
    try:
        doc_id = str(uuid.UUID(doc_id))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(404, "Document not found") from None
    return os.path.join(folder, f"{doc_id}.json")


def _owned(doc_id: str, client_id: str | None) -> None:
    """Results and question sets come from the document's text: only its owner (or the demo) may read them."""
    from models.database import Document, SessionLocal
    from services.demo import visible_to

    db = SessionLocal()
    try:
        if not db.query(Document.id).filter(Document.id == doc_id, visible_to(client_id)).first():
            raise HTTPException(404, "Document not found")
    finally:
        db.close()


# ── Async state (simple in-memory; swap for Redis in prod) ──
_running_evals: dict[str, str] = {}   # doc_id → "running" | "done" | "error"


@router.post("/golden-set", dependencies=[Depends(require_admin)])
async def create_golden_set(req: GoldenSetRequest):
    """Generate a golden Q&A set for the document. Cached unless regenerate=True."""
    golden_path = _doc_file(GOLDEN_DIR, req.doc_id)
    if os.path.exists(golden_path) and not req.regenerate:
        with open(golden_path, encoding="utf-8") as f:
            existing = json.load(f)
        return {
            "status":      "cached",
            "n_questions": len(existing),
            "golden_path": golden_path,
        }
    golden_set = generate_golden_set(
        doc_id=req.doc_id,
        n_questions=req.n_questions,
        output_path=golden_path,
    )
    return {
        "status":      "generated",
        "n_questions": len(golden_set),
        "golden_path": golden_path,
        "sample":      golden_set[:3],
    }


def _run_eval_task(doc_id: str, top_k: int, n_questions: int, run_faithfulness: bool):
    """Background task for running eval."""
    golden_path = _doc_file(GOLDEN_DIR, doc_id)
    results_path = _doc_file(RESULTS_DIR, doc_id)
    _running_evals[doc_id] = "running"
    try:
        run_full_eval(
            doc_id=doc_id,
            golden_path=golden_path,
            generate_golden=not os.path.exists(golden_path),
            n_questions=n_questions,
            top_k=top_k,
            output_path=results_path,
        )
        _running_evals[doc_id] = "done"
    except Exception as e:
        _running_evals[doc_id] = f"error: {e}"


@router.post("/run", dependencies=[Depends(require_admin)])
async def run_eval(req: EvalRequest, background_tasks: BackgroundTasks):
    """
    Kick off a full evaluation in the background.
    Poll GET /api/eval/results/{doc_id} for completion.
    """
    _doc_file(RESULTS_DIR, req.doc_id)                  # a well-formed id, before anything starts
    if _running_evals.get(req.doc_id) == "running":
        return {"status": "already_running", "doc_id": req.doc_id}

    background_tasks.add_task(
        _run_eval_task,
        doc_id=req.doc_id,
        top_k=req.top_k,
        n_questions=req.n_questions,
        run_faithfulness=req.run_faithfulness,
    )
    return {"status": "started", "doc_id": req.doc_id, "message": "Poll /api/eval/results/{doc_id} for results."}


@router.get("/status/{doc_id}")
def eval_status(doc_id: str, x_client_id: str | None = Header(None)):
    _doc_file(RESULTS_DIR, doc_id)
    _owned(doc_id, x_client_id)
    return {"doc_id": doc_id, "status": _running_evals.get(doc_id, "not_started")}


@router.get("/results/{doc_id}")
def get_results(doc_id: str, x_client_id: str | None = Header(None)):
    results_path = _doc_file(RESULTS_DIR, doc_id)
    _owned(doc_id, x_client_id)
    if not os.path.exists(results_path):
        status = _running_evals.get(doc_id, "not_started")
        raise HTTPException(404, f"No results found. Eval status: {status}")
    with open(results_path, encoding="utf-8") as f:
        return json.load(f)


@router.get("/golden-set/{doc_id}")
def get_golden_set(doc_id: str, limit: int = 20, x_client_id: str | None = Header(None)):
    golden_path = _doc_file(GOLDEN_DIR, doc_id)
    _owned(doc_id, x_client_id)
    if not os.path.exists(golden_path):
        raise HTTPException(404, "Golden set not found. POST /api/eval/golden-set first.")
    with open(golden_path, encoding="utf-8") as f:
        golden_set = json.load(f)
    return {
        "doc_id":      doc_id,
        "total":       len(golden_set),
        "questions":   golden_set[:limit],
    }


# ── Retrieval ablation benchmark (read-only, committed results) ──

_BENCH_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evals", "benchmark")


@router.get("/models")
def get_models():
    """
    M5: every model DocuMind trained or uses, with its headline metric against a baseline. Written from the
    measured results by `python -m training.cards` (services/data/models.json), never typed by hand.
    """
    path = Path(__file__).resolve().parents[1] / "services" / "data" / "models.json"
    if not path.exists():
        raise HTTPException(404, "Model summary not generated. Run python -m training.cards.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/features")
def get_feature_evals():
    """
    Every feature's measured quality from the eval queue's latest run (services/feature_evals.py): what was measured,
    k of n, its 95% interval, the models, date and code version. Public, no content: numbers only.
    """
    from services import feature_evals

    return feature_evals.latest()


@router.get("/benchmark")
def get_benchmark():
    """
    Results of evals/benchmark/run.py plus the questions they were measured on.
    Read-only: the benchmark is run offline and its results are committed.
    """
    results_path = os.path.join(_BENCH_DIR, "results.json")
    questions_path = os.path.join(_BENCH_DIR, "questions.jsonl")
    if not os.path.exists(results_path):
        raise HTTPException(404, "Benchmark has not been run. See evals/benchmark/run.py.")
    with open(results_path, encoding="utf-8") as f:
        results = json.load(f)
    with open(questions_path, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    results["questions"] = [
        {k: q[k] for k in ("id", "doc", "type", "question", "answer", "evidence")} for q in questions
    ]
    answers_path = os.path.join(_BENCH_DIR, "answers.json")
    if os.path.exists(answers_path):
        with open(answers_path, encoding="utf-8") as f:
            results["answers"] = json.load(f)
    compare_path = os.path.join(_BENCH_DIR, "answers-compare.json")   # agent vs RAG (compare_answers.py)
    if os.path.exists(compare_path):
        with open(compare_path, encoding="utf-8") as f:
            results["answers_compare"] = json.load(f)
    sweep_path = os.path.join(_BENCH_DIR, "sweep.json")
    if os.path.exists(sweep_path):
        with open(sweep_path, encoding="utf-8") as f:
            results["sweep"] = json.load(f)
    # 2.0 feature evals (each written by its own script under evals/): voice parity, Hindi parity,
    # follow-ups, briefs. The Benchmarks page shows a section for each one present.
    evals_dir = os.path.dirname(_BENCH_DIR)
    for key, rel in (("voice", ("voice", "results-en.json")), ("hindi", ("hindi", "results.json")),
                     ("followups", ("followups", "results.json")), ("brief", ("brief", "results.json")),
                     ("visuals", ("visuals", "results.json"))):
        path = os.path.join(evals_dir, *rel)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if key == "followups":
                data = {"summary": data.get("summary")}
            elif key == "visuals":           # Visuals 2: the summaries only (per-item rows stay in the file)
                data = {part: {"summary": r.get("summary"), "ran_at": r.get("ran_at")} for part, r in data.items()}
            elif key == "brief":
                data = {doc: {k: v for k, v in r.items() if k != "brief"} for doc, r in data.items()}
            results.setdefault("features", {})[key] = data
    return results


# ── R4 live evaluation: a nightly sample of real answers, judged on the server; aggregates only ──

@router.post("/live/run", dependencies=[Depends(require_admin)], status_code=202)
def run_live_eval(background: BackgroundTasks, day: str | None = None, sample: int | None = None):
    """Judge a sample of one day's answers (default yesterday, UTC) in the background. Operator only: the nightly
    GitHub Action calls this with ADMIN_TOKEN; it never receives any answer or passage text."""
    import datetime

    from services import live_eval

    try:
        when = datetime.date.fromisoformat(day) if day else None
    except ValueError as e:
        raise HTTPException(422, "day must be YYYY-MM-DD") from e
    when = when or live_eval.yesterday()
    n = max(1, min(sample or live_eval.SAMPLE, 100))
    to_judge = live_eval.planned(when, n)
    background.add_task(live_eval.run, when, n)
    return {"started": True, "day": when.isoformat(), "sample": n, "to_judge": to_judge}


@router.get("/live")
def live_eval_summary(days: int = 30):
    """R4: groundedness of real answers, per day: counts and averages only, never content."""
    from services import live_eval

    return live_eval.summary(max(1, min(days, 365)))
