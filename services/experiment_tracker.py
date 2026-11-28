"""
Lightweight MLflow wrapper.
Logs each eval run as an MLflow experiment so you have
before/after numbers tracked with git SHA.
"""
import json
import os
import tempfile

import mlflow

EXPERIMENT_NAME = "documind-rag-eval"


def _judge_model() -> str:
    """First provider:model in the judge chain (what evals will normally use)."""
    from services.llm_router import candidates

    chain = candidates("judge")
    return f"{chain[0].provider}:{chain[0].model}" if chain else "none"

def log_eval_run(results: dict, run_name: str = "eval") -> str:
    """Log eval results to MLflow. Returns run_id."""
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=run_name) as run:
        summary = results.get("summary", {})
        mlflow.log_metrics({
            "hit_rate_at_k":      summary.get("hit_rate_at_k", 0),
            "mrr":                summary.get("mrr", 0),
            "faithfulness_score": summary.get("faithfulness_score", 0),
        })
        mlflow.log_params({
            "top_k":       results.get("top_k", 5),
            "n_questions": results.get("n_questions", 0),
            "doc_id":      results.get("doc_id", ""),
            "retriever":   "bm25_dense_rrf_flashrank",
            "judge_model": _judge_model(),
        })
        # Log full results as artifact
        # Write and close the file before logging it, so the artifact is complete
        # (an open, unflushed temp file can upload empty on Windows), then clean up.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, f"{run_name}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, default=str)
            mlflow.log_artifact(path, "eval_results")
        return run.info.run_id