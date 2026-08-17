"""
MongoDB-backed chat message history.

Changes from V1:
- Reads config from settings (no hardcoded values).
- get_messages() respects MAX_HISTORY_MESSAGES to prevent unbounded context growth.
- Collection reference is obtained from the central mongo_client.
"""

from datetime import datetime, timezone
from typing import List

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage

from src.config.settings import settings
from src.db.mongo_client import db

collection = db["chat_history"]


class MongoDBChatMessageHistory(BaseChatMessageHistory):
    """Async chat history backed by MongoDB."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id

    async def add_message(self, message: BaseMessage) -> None:
        """Persist a message to MongoDB."""
        await collection.insert_one(
            {
                "session_id": self.session_id,
                "type": message.type,
                "content": message.content,
                "additional_kwargs": message.additional_kwargs,
                "timestamp": datetime.now(timezone.utc),
            }
        )

    async def get_messages(self) -> List[BaseMessage]:
        """
        Load the most recent MAX_HISTORY_MESSAGES messages for this session,
        in chronological order.
        """
        from langchain_core.messages import messages_from_dict

        limit = settings.MAX_HISTORY_MESSAGES
        cursor = (
            collection.find({"session_id": self.session_id})
            .sort("timestamp", -1)
            .limit(limit)
        )
        docs = await cursor.to_list(length=limit)
        docs.reverse()  # back to chronological order

        return messages_from_dict(
            [
                {
                    "type": d["type"],
                    "data": {
                        "content": d["content"],
                        "additional_kwargs": d.get("additional_kwargs", {}),
                    },
                }
                for d in docs
            ]
        )

    async def clear(self) -> None:
        """Delete all messages for this session."""
        await collection.delete_many({"session_id": self.session_id})


class ChatHistory:
    """Factory — returns a MongoDBChatMessageHistory for the given session."""

    @classmethod
    def get_session_history(cls, session_id: str) -> MongoDBChatMessageHistory:
        return MongoDBChatMessageHistory(session_id)
