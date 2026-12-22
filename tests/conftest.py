"""
Test setup: point the app at a throwaway SQLite DB and index dir *before*
anything imports config, so tests never touch real data or need a Groq key.
"""

import os
import sys
import tempfile

_TMP = tempfile.mkdtemp(prefix="documind-tests-")
# TEST_DATABASE_URL runs the suite on another database (R5: PostgreSQL, as in deploy/scale/), e.g.
#   docker run -d --rm -p 127.0.0.1:5433:5432 -e POSTGRES_PASSWORD=test postgres:16-alpine
#   TEST_DATABASE_URL=postgresql+psycopg://postgres:test@127.0.0.1:5433/postgres pytest
# It must be a throwaway database: every table is dropped first.
os.environ["DATABASE_URL"] = os.getenv("TEST_DATABASE_URL") or f"sqlite:///{os.path.join(_TMP, 'test.db')}"
os.environ["INDEX_DIR"] = os.path.join(_TMP, "indexes")
os.environ["UPLOAD_DIR"] = os.path.join(_TMP, "uploads")
os.environ["ARTIFACT_DIR"] = os.path.join(_TMP, "artifacts")
os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
os.environ["LLM_MAX_RETRIES"] = "0"
# Never send test traffic to a real Langfuse project (set before config loads .env,
# which doesn't override variables that already exist).
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""
# No model warm-up, demo ingestion or data mirroring during tests; limits tested explicitly.
os.environ["DOCUMIND_BACKGROUND"] = "0"
os.environ["DOCUMIND_WARMUP"] = "0"
os.environ["HF_DATA_REPO"] = ""
os.environ["LIMITS_ENABLED"] = "0"
# The web app's origin the connector tests return to. config reads it once, when it's first imported, and any test
# may be first: set here, before all of them (CI has no .env; a per-file setdefault came too late in a full run).
os.environ.setdefault("CORS_ORIGINS", "http://localhost:3100")
# A developer's .env may hold the live dataset key (config.py loads .env, which never overrides what's set here);
# the snapshot tests set their own keys.
os.environ["DATA_ENCRYPTION_KEY"] = ""
# Uploads parse in-process here (a child process per upload would only slow the suite); test_safe_parse.py
# covers the isolated path.
os.environ["PARSE_ISOLATED"] = "0"
# Jobs (indexing, generated views) run inside enqueue(): tests see results without worker threads.
os.environ["JOBS_INLINE"] = "1"
# The second look after a refusal calls the answer model again: off unless a test turns it on (test_second_look.py).
os.environ["FEATURE_SECOND_LOOK"] = "0"
# Trained models (M1 intent, M2 verifier, M4 entities) are off: tests use rules or fakes, never a Hub download.
os.environ["INTENT_MODEL"] = "0"
os.environ["VERIFIER_MODEL"] = "0"
os.environ["ENTITY_MODEL"] = "0"
os.makedirs(os.environ["INDEX_DIR"], exist_ok=True)
os.makedirs(os.environ["UPLOAD_DIR"], exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if os.getenv("TEST_DATABASE_URL"):
    from sqlalchemy import create_engine, text  # noqa: E402

    with create_engine(os.environ["TEST_DATABASE_URL"]).begin() as _c:
        _c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_breakers():
    """R5 circuit breakers are process-wide: one test's rate-limited fake model must not cool down the next test's."""
    from services import llm_router, web_lookup

    llm_router._cooldown.clear()
    llm_router._failures.clear()
    web_lookup._down_until.clear()
    yield
