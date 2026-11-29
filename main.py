# pyrefly: ignore [missing-import]
import os

from fastapi import FastAPI

# pyrefly: ignore [missing-import]
from fastapi.middleware.cors import CORSMiddleware

from config import INDEX_DIR, UPLOAD_DIR
from models.database import init_db
from routers import chat, documents, search, settings
from routers import eval as eval_router

app = FastAPI(title="DocuMind AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://documind-ai-ashy-ten.vercel.app",
        "https://documind-ai-csdata294-3679s-projects.vercel.app",
        "https://documind-79yy75tae-csdata294-3679s-projects.vercel.app",
        ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(search.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(settings.router)
app.include_router(eval_router.router)

@app.on_event("startup")
async def startup():
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)
    init_db()

@app.on_event("shutdown")
def flush_traces():
    from services import tracing

    tracing.shutdown()


@app.get("/")
def root():
    return {"status": "DocuMind backend running", "version": "1.0.0"}

@app.get("/health")
def health():
    return {"healthy": True}