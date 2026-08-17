# Adaptive-RAG V2 — Multi-stage Dockerfile
#
# Stage 1: Python dependency installation (cached layer)
# Stage 2: Runtime image
#
# External services (Qdrant Cloud, MongoDB Atlas, OpenAI) are NOT
# containerized here — they run as managed services and are configured
# via environment variables.
#
# Build:
#   docker build -t adaptive-rag:v2 .
#
# Run FastAPI:
#   docker run -p 8000:8000 --env-file .env adaptive-rag:v2 api
#
# Run Streamlit:
#   docker run -p 8501:8501 --env-file .env adaptive-rag:v2 streamlit

FROM python:3.11-slim AS base

WORKDIR /app

# System dependencies for PyPDF, Qdrant client, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Dependency layer (cached unless requirements.txt changes)
# ---------------------------------------------------------------------------
FROM base AS deps

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Runtime image
# ---------------------------------------------------------------------------
FROM deps AS runtime

COPY . .

# Create non-root user for security
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser
USER appuser

# FastAPI
EXPOSE 8000
# Streamlit
EXPOSE 8501

# Entrypoint: choose "api" or "streamlit"
COPY docker-entrypoint.sh /docker-entrypoint.sh
ENTRYPOINT ["/docker-entrypoint.sh"]
CMD ["api"]
