"""
MongoDB async client (Motor) with startup initialization.

Exports:
    client  — AsyncIOMotorClient
    db      — database handle (AsyncIOMotorDatabase)
    init_mongodb()  — idempotent startup: creates required indexes
"""

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from src.config.settings import settings
from src.core.logger import get_logger

logger = get_logger(__name__)

client: AsyncIOMotorClient = AsyncIOMotorClient(settings.MONGODB_URL)
db: AsyncIOMotorDatabase = client[settings.MONGODB_DB_NAME]


async def init_mongodb() -> None:
    """Create required indexes. Safe to call multiple times (idempotent)."""
    # chat_history: fast lookup by session and chronological sort
    await db["chat_history"].create_index(
        [("session_id", 1), ("timestamp", 1)], background=True
    )
    # documents: fast lookup of all documents owned by a session
    await db["documents"].create_index([("user_id", 1)], background=True)
    await db["documents"].create_index([("doc_id", 1)], unique=True, background=True)
    logger.info("MongoDB indexes verified")
