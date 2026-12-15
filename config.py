# pyrefly: ignore [missing-import]
import os

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/documind.db")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./data/uploads")
INDEX_DIR = os.getenv("INDEX_DIR", "./data/indexes")
ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "./data/artifacts")   # generated files (audio, images)

DEFAULT_CHUNK_SIZE = 1024
DEFAULT_CHUNK_OVERLAP = 128
DEFAULT_TOP_K = 5
DEFAULT_TEMPERATURE = 0.7
DEFAULT_RESPONSE_MODE = "detailed"

# The web app's origins: CORS, the MCP endpoint, and where connector sign-ins may return to.
WEB_ORIGINS = [
    "http://localhost:3000",
    "https://documind-ai-ashy-ten.vercel.app",
    "https://documind-ai-csdata294-3679s-projects.vercel.app",
    "https://documind-79yy75tae-csdata294-3679s-projects.vercel.app",
    # Extra frontends without a code change, e.g. CORS_ORIGINS=https://my-preview.vercel.app
    *[o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()],
]
