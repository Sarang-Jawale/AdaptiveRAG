"""
Qdrant vector-database client and startup initialization.

Exports:
    get_qdrant_client()  — returns the process-level QdrantClient singleton
    init_qdrant()        — idempotent startup: creates collection + payload index
"""

import asyncio
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
    FilterSelector,
)

from src.config.settings import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

_qdrant_client: Optional[QdrantClient] = None


def get_qdrant_client() -> QdrantClient:
    """Return the singleton QdrantClient, creating it on first call."""
    global _qdrant_client
    if _qdrant_client is None:
        kwargs: dict = {"url": settings.QDRANT_URL}
        if settings.QDRANT_API_KEY:
            kwargs["api_key"] = settings.QDRANT_API_KEY
        _qdrant_client = QdrantClient(**kwargs)
        logger.info("Qdrant client created: %s", settings.QDRANT_URL)
    return _qdrant_client


def _init_qdrant_sync() -> None:
    """Synchronous body for Qdrant initialisation — run via asyncio.to_thread."""
    client = get_qdrant_client()
    collection_name = settings.QDRANT_COLLECTION

    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=settings.EMBEDDING_DIMENSION,
                distance=Distance.COSINE,
            ),
        )
        logger.info("Qdrant collection created: %s", collection_name)
    else:
        logger.info("Qdrant collection already exists: %s", collection_name)

    # Payload index on user_id enables efficient per-user filtering.
    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name="user_id",
            field_schema="keyword",
        )
        logger.info("Qdrant payload index created on user_id")
    except Exception as exc:
        # Index already exists — not an error.
        logger.debug("Qdrant payload index creation skipped: %s", exc)


async def init_qdrant() -> None:
    """Idempotent startup coroutine. Safe to call multiple times."""
    await asyncio.to_thread(_init_qdrant_sync)


# Re-export model types so callers can import from one place.
__all__ = [
    "get_qdrant_client",
    "init_qdrant",
    "Filter",
    "FieldCondition",
    "MatchValue",
    "PointStruct",
    "FilterSelector",
]
