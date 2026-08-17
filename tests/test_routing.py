"""
Tests for query routing logic.

Covers:
- route_after_classify maps known route strings correctly
- classify_query node sets state["route"] from LLM structured output
- Fallback to "general" when LLM raises an exception
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.runnables import RunnableLambda

from src.tools.graph_tools import route_after_classify


# ---------------------------------------------------------------------------
# route_after_classify (pure function — no mocking needed)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("route,expected_node", [
    ("index", "retrieve_chunks"),
    ("search", "web_search"),
    ("general", "general_llm"),
])
def test_route_after_classify_known_routes(route, expected_node):
    state = {"route": route}
    assert route_after_classify(state) == expected_node


def test_route_after_classify_unknown_falls_back():
    state = {"route": "something_unexpected"}
    assert route_after_classify(state) == "general_llm"


def test_route_after_classify_empty_string():
    state = {"route": ""}
    assert route_after_classify(state) == "general_llm"


# ---------------------------------------------------------------------------
# classify_query node
# ---------------------------------------------------------------------------

async def test_classify_query_index_route(sample_state):
    """LLM returns 'index' → state route is set to 'index'."""
    from src.models.route_identifier import RouteIdentifier

    # Use RunnableLambda so the pipe chain (prompt | mock) works correctly
    async def mock_invoke(_):
        return RouteIdentifier(route="index")

    structured = RunnableLambda(mock_invoke)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured)

    import src.rag.nodes as nodes_mod
    original = nodes_mod.llm
    nodes_mod.llm = mock_llm
    try:
        from src.rag.nodes import classify_query
        result = await classify_query(sample_state)
        assert result["route"] == "index"
        assert "classify_query" in result["node_trace"]
    finally:
        nodes_mod.llm = original


async def test_classify_query_falls_back_on_exception(sample_state):
    """When LLM raises, route falls back to 'general'."""

    async def mock_invoke(_):
        raise RuntimeError("LLM unavailable")

    structured = RunnableLambda(mock_invoke)
    mock_llm = MagicMock()
    mock_llm.with_structured_output = MagicMock(return_value=structured)

    import src.rag.nodes as nodes_mod
    original = nodes_mod.llm
    nodes_mod.llm = mock_llm
    try:
        from src.rag.nodes import classify_query
        result = await classify_query(sample_state)
        assert result["route"] == "general"
    finally:
        nodes_mod.llm = original
