"""
Shared training plumbing: MLflow tracking, model cards, ONNX export and Hub publishing.

Runs in the training environment (torch + transformers; see training/README.md), not the app's venv.
Models are published under cs-hug/ with a model card; the app downloads a pinned revision.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUB_OWNER = os.getenv("HUB_OWNER", "cs-hug")


@contextmanager
def tracked(experiment: str, run_name: str, params: dict):
    """An MLflow run in the repo's existing tracker (sqlite:///mlflow.db); a no-op if MLflow is missing."""
    try:
        import mlflow
    except ImportError:
        yield None
        return
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        yield run


def log_metrics(metrics: dict, step: int | None = None) -> None:
    try:
        import mlflow

        if mlflow.active_run():
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, int | float)}, step=step)
    except ImportError:
        pass


CARD = """---
license: {license}
language: {languages}
base_model: {base}
pipeline_tag: {pipeline_tag}
tags: [documind, onnx]
---

# {title}

{summary}

Part of [DocuMind](https://github.com/cs-gitrp/documind-backend), a document assistant. Built with the scripts
in `training/{folder}/` of that repo (free CPU or Kaggle/Colab GPU); runs on ONNX Runtime on a CPU, no PyTorch.

## Data

{data}

## Results

{results}

## How it is used

{usage}

## Limits

{limits}

## Licence

{license_note}
"""


def write_card(out_dir: Path, **fields: str) -> Path:
    path = out_dir / "README.md"
    path.write_text(CARD.format(**fields), encoding="utf-8")
    return path


def publish(out_dir: Path, repo_name: str, files: list[str], dry_run: bool = True, private: bool = False) -> str:
    """
    Upload a model folder to the Hub and return the commit hash to pin in the app.
    With dry_run (the default) nothing is uploaded: the card and file list are checked and printed.
    """
    repo = f"{HUB_OWNER}/{repo_name}"
    missing = [f for f in ["README.md", *files] if not (out_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"{repo}: missing {missing}")
    sizes = {f: round((out_dir / f).stat().st_size / 1e6, 1) for f in ["README.md", *files]}
    if dry_run:
        print(f"[dry run] would publish {repo}: {json.dumps(sizes)}")
        print((out_dir / "README.md").read_text(encoding="utf-8")[:1200])
        return "dry-run"
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    info = api.upload_folder(repo_id=repo, folder_path=str(out_dir), allow_patterns=["README.md", *files],
                             commit_message=f"publish {repo_name}")
    print("published", repo, info.oid)
    return info.oid


class TokenBudget:
    """
    Caps the LLM tokens one data-generation run may spend. The live app uses the same free keys, so a run
    can use the free tiers fully, but this cap makes a runaway loop impossible; the run resumes from its
    cache the next day. Counted from the router's own metering.
    """

    PROVIDERS = ("groq", "gemini", "openrouter")

    def __init__(self, limit: int) -> None:
        from services import quota

        self.limit = limit
        self._quota = quota
        self.start = {p: quota.used(f"tokens:{p}") for p in self.PROVIDERS}

    def spent(self) -> int:
        return sum(self._quota.used(f"tokens:{p}") - self.start[p] for p in self.PROVIDERS)

    def exhausted(self) -> bool:
        if self.spent() >= self.limit:
            print(f"token budget reached ({self.spent()} >= {self.limit}); stopping, rerun tomorrow to resume")
            return True
        return False


# Teachers vetted for this work (strong, multilingual enough for Hindi): used in order, each up to its free
# limit. gpt-oss-20b is last because the live app answers with it.
DEFAULT_TEACHERS = "groq:openai/gpt-oss-120b,gemini:gemini-3.5-flash-lite,groq:openai/gpt-oss-20b"


def pin_models(specs: str = DEFAULT_TEACHERS) -> list[str]:
    """
    Use only these models ("provider:model", comma-separated, in order) for every LLM call in this process.
    When all of them are rate-limited the router raises AllProvidersFailed and the run stops (resuming
    tomorrow) instead of falling back to models nobody vetted.
    """
    from services.llm_router import ROLES

    pairs = [s.strip().split(":", 1) for s in specs.split(",") if s.strip()]
    providers: list[str] = []
    for prov, _ in pairs:
        if prov not in providers:
            providers.append(prov)
    os.environ["LLM_PROVIDERS"] = ",".join(providers)
    for prov in providers:
        models = ",".join(m for p, m in pairs if p == prov)
        for role in ROLES:
            os.environ[f"{prov.upper()}_MODEL_{role.upper()}"] = models
    return [f"{p}:{m}" for p, m in pairs]


class QualityGate:
    """Stops a run when too many recent replies are unusable (malformed JSON, missing fields)."""

    def __init__(self, window: int = 10, max_bad: int = 3) -> None:
        self.window, self.max_bad, self.recent = window, max_bad, []

    def record(self, ok: bool) -> None:
        self.recent = (self.recent + [ok])[-self.window:]

    def failing(self) -> bool:
        if self.recent.count(False) >= self.max_bad:
            print(f"quality gate: {self.recent.count(False)} of the last {len(self.recent)} replies were unusable; stopping")
            return True
        return False


def call_with_patience(fn, *args, waits: tuple[int, ...] = (65, 130), **kwargs):
    """
    Run an LLM call; if every vetted teacher is rate-limited, wait out the per-minute windows (65 s, then
    130 s) and try again. A failure after that is a daily limit or an outage: the AllProvidersFailed is
    raised so the run stops and resumes tomorrow.
    """
    import time

    from services.llm_router import AllProvidersFailed

    for wait in (*waits, None):
        try:
            return fn(*args, **kwargs)
        except AllProvidersFailed as e:
            if wait is None:
                raise
            print(f"  all teachers busy ({str(e)[:120]}); waiting {wait}s for the per-minute limits")
            time.sleep(wait)
    return None
