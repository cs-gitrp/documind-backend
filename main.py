# pyrefly: ignore [missing-import]
import asyncio
import faulthandler
import logging
import os
import signal
import time
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI

# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware

from config import ARTIFACT_DIR, INDEX_DIR, UPLOAD_DIR
from models.database import init_db
from routers import (
    account,
    artifacts,
    chat,
    check,
    collections,
    connectors,
    documents,
    features,
    feedback,
    mcp_oauth,
    pairing,
    pins,
    private,
    search,
    settings,
    share,
    team,
    telegram,
    versions,
    voice,
)
from routers import eval as eval_router

logger = logging.getLogger("documind")

# the web app's origins: CORS, MCP, connector sign-in returns
from config import WEB_ORIGINS  # noqa: E402

# MCP is optional: a host can lack MCP 2.x (Hugging Face Spaces pin MCP 1.x for Gradio; app.py
# installs 2.x at startup and sets DOCUMIND_DISABLE_MCP=1 if that fails). The rest of the API
# must still start. Build the route first: the session manager only exists afterwards.
MCP_ROUTES: list = []
MCP_SESSIONS = None
MCP_ERROR: str | None = None
if os.getenv("DOCUMIND_DISABLE_MCP") != "1":
    try:
        from mcp_server import server as mcp

        MCP_ROUTES = mcp.http_routes(WEB_ORIGINS)
        MCP_SESSIONS = mcp.server.session_manager
    except ImportError as e:  # wrong or missing MCP SDK
        MCP_ERROR = f"{type(e).__name__}: {e}"
else:
    MCP_ERROR = "disabled by DOCUMIND_DISABLE_MCP"


SYNC_SECONDS = int(os.getenv("SYNC_SECONDS", "60"))
PRUNE_SECONDS = 6 * 3600


def _warm_models() -> None:
    from services.embeddings import get_model
    from services.retrieval import get_reranker

    try:
        get_model().encode(["warm up"])
        from flashrank import RerankRequest

        get_reranker().rerank(RerankRequest(query="warm up", passages=[{"id": 0, "text": "warm up"}]))
        logger.info("models warm")
    except Exception as e:  # noqa: BLE001 — warming is an optimisation
        logger.warning("warm-up: %s", e)


def _startup_jobs() -> None:
    """Warm the models (first question isn't slow) and add demo documents."""
    from services import demo
    from services.embeddings import get_model
    from services.retrieval import get_reranker

    try:
        get_model().encode(["warm up"])
        get_reranker()
        logger.info("models warm; demo documents built: %d", demo.seed())
    except Exception as e:  # noqa: BLE001 — background work must never take the API down
        logger.warning("startup jobs: %s", e)


def _run_steps(steps) -> list:
    """One failing step must not stop the others, or the maintenance loop: copies and clean-ups would end until a restart.
    Returns the steps that failed."""
    from services import persistence

    failed = []
    for step in steps:
        try:
            step()
        except Exception as e:  # noqa: BLE001
            failed.append(step)
            logger.warning("maintenance: %s failed: %s", getattr(step, "__name__", step), e)
            persistence.STATUS["last_error"] = f"maintenance: {type(e).__name__}: {str(e)[:200]}"
    if not failed and (persistence.STATUS.get("last_error") or "").startswith("maintenance:"):
        persistence.STATUS["last_error"] = None             # over: /health and the monitor go green again
    return failed


async def _maintenance(stop: asyncio.Event) -> None:
    from services import distill, persistence

    await anyio.to_thread.run_sync(_startup_jobs)
    last_prune = None                                           # expired data goes in the first round
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=SYNC_SECONDS)
        except asyncio.TimeoutError:
            pass
        steps = [distill.flush,                                 # deletions Distill has not confirmed yet
                 persistence.sync, persistence.clear_history]
        if last_prune is None or time.monotonic() - last_prune > PRUNE_SECONDS:
            steps.insert(0, persistence.prune)
        failed = await anyio.to_thread.run_sync(_run_steps, steps)
        if persistence.prune in steps and persistence.prune not in failed:      # a failed one is tried again next round
            last_prune = time.monotonic()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from services import persistence

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    await anyio.to_thread.run_sync(persistence.restore)   # before the database is first opened
    init_db()
    persistence.recover_interrupted()          # requeues interrupted jobs before the workers start
    from services import queue

    queue.start()
    stop = asyncio.Event()
    task = asyncio.create_task(_maintenance(stop)) if os.getenv("DOCUMIND_BACKGROUND", "1") != "0" else None
    if task is None and os.getenv("DOCUMIND_WARMUP", "1") != "0":
        # API replicas (deploy/scale/) leave demo documents and pruning to the worker, but still load the
        # models now: otherwise each replica's first questions wait 5-9 s for them (measured with Locust).
        asyncio.create_task(anyio.to_thread.run_sync(_warm_models))
    try:
        if MCP_SESSIONS is not None:
            async with MCP_SESSIONS.run():
                yield
        else:
            yield
    finally:
        stop.set()
        queue.stop()
        if task:
            task.cancel()
        await anyio.to_thread.run_sync(persistence.sync)      # last changes before the container stops
        from services import tracing

        tracing.shutdown()


app = FastAPI(title="DocuMind AI API", version="1.0.0", lifespan=lifespan)

# `kill -USR1 <pid>` (docker kill -s USR1 <container>) prints every thread's stack to the log: how to see what
# a stuck or overloaded server is waiting on without attaching a debugger. Not on Windows (no SIGUSR1).
if hasattr(signal, "SIGUSR1"):
    faulthandler.register(signal.SIGUSR1, all_threads=True)

# A1: sign-in tokens and device links become the owner every route filters by. Added before CORS, so CORS is the
# outer layer and a refused sign-in's 401 still reaches the browser readably.
from services.account_middleware import AccountMiddleware  # noqa: E402

app.add_middleware(AccountMiddleware)
from services.mcp_oauth_gate import McpAuthGate  # noqa: E402

app.add_middleware(McpAuthGate)          # /mcp without credentials: 401 naming the sign-in, so assistants offer it
app.add_middleware(
    CORSMiddleware,
    allow_origins=WEB_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id", "Content-Disposition", "WWW-Authenticate"],   # Content-Disposition: export file names (D3)
)

app.include_router(search.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(settings.router)
app.include_router(eval_router.router)
app.include_router(artifacts.router)
app.include_router(features.router)
app.include_router(feedback.router)
app.include_router(share.router)
app.include_router(collections.router)
app.include_router(team.router)
app.include_router(versions.router)
app.include_router(pins.router)
app.include_router(voice.router)
app.include_router(pairing.router)
app.include_router(account.router)
app.include_router(connectors.router)
app.include_router(check.router)
app.include_router(mcp_oauth.router)
app.include_router(telegram.router)
app.include_router(private.router)
app.router.routes.extend(MCP_ROUTES)   # Streamable HTTP MCP endpoint at /mcp


@app.get("/")
def root():
    return {"status": "DocuMind backend running", "version": "1.0.0", "mcp": "/mcp" if MCP_ROUTES else None}


def _pool_status() -> dict:
    from models.database import engine

    pool = engine.pool
    return {k: getattr(pool, k)() for k in ("size", "checkedout", "overflow") if hasattr(pool, k)}


@app.get("/health")
def health():
    from services import admission, llm_router, persistence, queue, shared

    return {"healthy": True, **shared.status(),            # R5: which replica answered; Redis up/down/off
            "mcp": bool(MCP_ROUTES), **({"mcp_error": MCP_ERROR} if MCP_ERROR else {}),
            "persistence": persistence.status(),
            "db_pool": _pool_status(),                    # R5: connections in use vs the pool's size
            "answers": admission.status(),                # answers streaming now, the cap, and how many were turned away
            "queue": queue.stats(),                       # R5: workers and jobs by status
            "llm_cooling": llm_router.breaker_state()}    # R5: models skipped for now, seconds left
