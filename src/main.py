"""
FastAPI application entry point for Adaptive-RAG V2.

Startup sequence:
  1. Configure structured logging
  2. Initialise MongoDB connection + indexes
  3. Initialise Qdrant collection + payload index

All initialisation is async-safe and idempotent — already-existing
collections or indexes are handled gracefully.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router
from src.config.settings import settings
from src.core.logger import configure_logging, get_logger
from src.db.mongo_client import init_mongodb
from src.db.qdrant_client import init_qdrant

configure_logging(settings.LOG_LEVEL)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Async context manager for startup and shutdown lifecycle."""
    logger.info("Adaptive-RAG V2 starting up…")
    await init_mongodb()
    await init_qdrant()
    logger.info("All backends initialised. Ready to serve requests.")
    yield
    # Shutdown — Motor and Qdrant clients are module-level singletons;
    # their connections close when the process exits.
    logger.info("Adaptive-RAG V2 shutting down.")


app = FastAPI(
    title="Adaptive-RAG V2",
    description=(
        "Adaptive Retrieval-Augmented Generation API. "
        "Routes queries to document retrieval, web search, or direct LLM response "
        "based on query intent. Supports multi-document, session-isolated ingestion."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health", tags=["health"])
async def health() -> dict:
    """
    Basic liveness check.

    Returns 200 when the process is up. Does not probe Qdrant or MongoDB —
    those are initialised at startup and will prevent the process from starting
    if they fail.
    """
    return {"status": "ok", "version": "2.0.0"}
