# pyrefly: ignore [missing-import]
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware

from config import INDEX_DIR, UPLOAD_DIR
from mcp_server import server as mcp
from models.database import init_db
from routers import chat, documents, search, settings
from routers import eval as eval_router

WEB_ORIGINS = [
    "http://localhost:3000",
    "https://documind-ai-ashy-ten.vercel.app",
    "https://documind-ai-csdata294-3679s-projects.vercel.app",
    "https://documind-79yy75tae-csdata294-3679s-projects.vercel.app",
    # Extra frontends without a code change, e.g. CORS_ORIGINS=https://my-preview.vercel.app
    *[o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()],
]

# Build the MCP route first: the session manager only exists afterwards.
MCP_ROUTES = mcp.http_routes(WEB_ORIGINS)
MCP_SESSIONS = mcp.server.session_manager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)
    init_db()
    async with MCP_SESSIONS.run():
        yield
    from services import tracing

    tracing.shutdown()


app = FastAPI(title="DocuMind AI API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=WEB_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id"],
)

app.include_router(search.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(settings.router)
app.include_router(eval_router.router)
app.router.routes.extend(MCP_ROUTES)   # Streamable HTTP MCP endpoint at /mcp


@app.get("/")
def root():
    return {"status": "DocuMind backend running", "version": "1.0.0", "mcp": "/mcp"}


@app.get("/health")
def health():
    return {"healthy": True}
