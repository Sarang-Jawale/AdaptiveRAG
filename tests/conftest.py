"""
Shared fixtures for Adaptive-RAG V2 tests.

Module-level env vars are set here (before any src module is imported)
so that ChatOpenAI / OpenAIEmbeddings don't raise on missing credentials
during test collection.

Tests that need live backends (Qdrant, MongoDB, OpenAI) are marked
@pytest.mark.integration and are skipped by default.  Run them with:

    pytest -m integration
"""

# Set fake credentials BEFORE any src module is imported.
# This must be at the very top of conftest.py so it runs during
# pytest collection, before test files are imported and their
# @patch decorators resolve module attributes.
import os
os.environ.setdefault("OPENAI_API_KEY", "sk-test-fake-00000000000000000000000000000000000")
os.environ.setdefault("TAVILY_API_KEY", "tvly-test-fake")
os.environ.setdefault("MONGODB_URL", "mongodb://localhost:27017")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
os.environ.setdefault("QDRANT_API_KEY", "")
os.environ.setdefault("API_KEY", "")

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import HumanMessage


# ---------------------------------------------------------------------------
# Common mock factories
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_qdrant_client():
    client = MagicMock()
    client.search = MagicMock(return_value=[])
    client.upsert = MagicMock()
    client.delete = MagicMock()
    return client


@pytest.fixture
def mock_embeddings():
    emb = AsyncMock()
    emb.aembed_documents = AsyncMock(return_value=[[0.1] * 1536])
    emb.aembed_query = AsyncMock(return_value=[0.1] * 1536)
    return emb


@pytest.fixture
def mock_llm():
    llm = AsyncMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content="mocked response"))
    return llm


@pytest.fixture
def sample_state():
    """Minimal valid V2 State for node tests."""
    return {
        "messages": [HumanMessage(content="What is LangGraph?")],
        "user_id": "test-session-001",
        "original_query": "What is LangGraph?",
        "current_query": "What is LangGraph?",
        "route": "",
        "retrieved_chunks": [],
        "relevant_chunks": [],
        "context_str": "",
        "web_sources": [],
        "retry_count": 0,
        "MAX_RETRIES": 2,
        "generated_answer": "",
        "is_faithful": None,
        "regenerated": False,
        "node_trace": [],
        "token_usage": {},
    }
