# ─── Stage 1: Builder ────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# System deps for PyMuPDF (fitz) and faiss
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# EXTRA_REQUIREMENTS: e.g. requirements-scale.txt (the PostgreSQL driver) for deploy/scale/.
ARG EXTRA_REQUIREMENTS=""
COPY requirements*.txt ./
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt \
        ${EXTRA_REQUIREMENTS:+-r $EXTRA_REQUIREMENTS}

# ─── Stage 2: Runtime ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Only runtime system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy source
COPY . .

# Create data directories (volume-mounted in prod; pre-created here for safety)
RUN mkdir -p data/uploads data/indexes evals/golden evals/results

# Non-root user (security best practice)
RUN useradd -m -u 1001 appuser && chown -R appuser:appuser /app
USER appuser

# Pre-download both ONNX models at build time so cold starts are fast
RUN python -c "from services.embeddings import get_model; from services.retrieval import get_reranker; get_model(); get_reranker()"

EXPOSE 8000

# One worker: each worker loads both models (~300 MB), and the app is I/O-bound on LLM calls.
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--log-level", "info"]
