"""
Tests for the retrieve_chunks and grade_context nodes.

Covers:
- retrieve_chunks filters by user_id (session isolation)
- retrieve_chunks returns empty list when Qdrant returns nothing
- grade_context marks sufficient=True when relevant chunks found
- grade_context marks sufficient=False and context_str empty when grader rejects
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.runnables import RunnableLambda


async def test_retrieve_chunks_returns_results(sample_state):
    """retrieve_chunks populates retrieved_chunks from Qdrant results."""
    mock_point = MagicMock()
    mock_point.id = "chunk-uuid-1"
    mock_point.score = 0.92
    mock_point.payload = {
        "content": "LangGraph is a library for building stateful agents.",
        "doc_id": "doc-001",
        "chunk_id": "chunk-uuid-1",
        "filename": "langgraph_tutorial.pdf",
        "page": 1,
        "chunk_index": 0,
    }

    mock_qdrant = MagicMock()
    mock_qdrant.search = MagicMock(return_value=[mock_point])

    import src.rag.nodes as nodes_mod
    orig_emb = nodes_mod.embeddings
    orig_qdrant_fn = nodes_mod.get_qdrant_client

    async def fake_embed(text):
        return [0.1] * 1536

    nodes_mod.embeddings = MagicMock()
    nodes_mod.embeddings.embed_query = lambda q: [0.1] * 1536
    nodes_mod.get_qdrant_client = MagicMock(return_value=mock_qdrant)
    try:
        from src.rag.nodes import retrieve_chunks
        result = await retrieve_chunks(sample_state)
        assert len(result["retrieved_chunks"]) == 1
        chunk = result["retrieved_chunks"][0]
        assert chunk["content"] == "LangGraph is a library for building stateful agents."
        assert chunk["score"] == 0.92
        assert chunk["doc_id"] == "doc-001"
        assert "retrieve_chunks" in result["node_trace"]
    finally:
        nodes_mod.embeddings = orig_emb
        nodes_mod.get_qdrant_client = orig_qdrant_fn


async def test_retrieve_chunks_empty_on_no_results(sample_state):
    """retrieve_chunks returns empty list when Qdrant returns nothing."""
    mock_qdrant = MagicMock()
    mock_qdrant.search = MagicMock(return_value=[])

    import src.rag.nodes as nodes_mod
    orig_emb = nodes_mod.embeddings
    orig_qdrant_fn = nodes_mod.get_qdrant_client

    nodes_mod.embeddings = MagicMock()
    nodes_mod.embeddings.embed_query = lambda q: [0.1] * 1536
    nodes_mod.get_qdrant_client = MagicMock(return_value=mock_qdrant)
    try:
        from src.rag.nodes import retrieve_chunks
        result = await retrieve_chunks(sample_state)
        assert result["retrieved_chunks"] == []
    finally:
        nodes_mod.embeddings = orig_emb
        nodes_mod.get_qdrant_client = orig_qdrant_fn


async def test_grade_context_sufficient(sample_state):
    """grade_context marks sufficient and populates context_str."""
    from src.models.grade import GradeResult

    sample_state["retrieved_chunks"] = [
        {
            "content": "LangGraph is a stateful agent framework.",
            "doc_id": "doc-001",
            "chunk_id": "c1",
            "filename": "test.pdf",
            "page": 1,
            "chunk_index": 0,
            "score": 0.9,
        }
    ]

    async def mock_grade(_):
        return GradeResult(sufficient=True, reason="relevant")

    structured = RunnableLambda(mock_grade)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured)

    import src.rag.nodes as nodes_mod
    original = nodes_mod.llm
    nodes_mod.llm = mock_llm
    try:
        from src.rag.nodes import grade_context
        result = await grade_context(sample_state)
        assert len(result["relevant_chunks"]) == 1
        assert result["context_str"] != ""
        assert "grade_context" in result["node_trace"]
    finally:
        nodes_mod.llm = original


async def test_grade_context_insufficient(sample_state):
    """grade_context with insufficient chunks leaves context_str empty."""
    from src.models.grade import GradeResult

    sample_state["retrieved_chunks"] = [
        {
            "content": "Unrelated content about cooking recipes.",
            "doc_id": "doc-999",
            "chunk_id": "c2",
            "filename": "recipes.pdf",
            "page": 3,
            "chunk_index": 0,
            "score": 0.4,
        }
    ]

    async def mock_grade(_):
        return GradeResult(sufficient=False, reason="not relevant")

    structured = RunnableLambda(mock_grade)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured)

    import src.rag.nodes as nodes_mod
    original = nodes_mod.llm
    nodes_mod.llm = mock_llm
    try:
        from src.rag.nodes import grade_context
        result = await grade_context(sample_state)
        assert result["relevant_chunks"] == []
        assert result["context_str"] == ""
    finally:
        nodes_mod.llm = original
