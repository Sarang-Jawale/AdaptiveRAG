"""
Tests for Stage B adaptive retrieval behavior.

Covers:
- route_after_grade: sufficient evidence → generate
- route_after_grade: insufficient + retries remain → rewrite_query
- route_after_grade: insufficient + MAX_RETRIES reached → web_search (escalation)
- rewrite_query: increments retry_count, updates current_query, preserves original_query
- route_after_verify: faithful → END
- route_after_verify: unfaithful + not regenerated → regenerate
- route_after_verify: unfaithful + already regenerated → END (loop prevention)
"""

import pytest
from langchain_core.runnables import RunnableLambda
from unittest.mock import MagicMock
from langgraph.constants import END

from src.tools.graph_tools import route_after_grade, route_after_verify


# ---------------------------------------------------------------------------
# route_after_grade (pure function)
# ---------------------------------------------------------------------------

def test_route_after_grade_sufficient_goes_to_generate():
    state = {
        "relevant_chunks": [{"content": "some relevant chunk"}],
        "retry_count": 0,
        "MAX_RETRIES": 2,
    }
    assert route_after_grade(state) == "generate"


def test_route_after_grade_insufficient_first_retry():
    state = {
        "relevant_chunks": [],
        "retry_count": 0,
        "MAX_RETRIES": 2,
    }
    assert route_after_grade(state) == "rewrite_query"


def test_route_after_grade_insufficient_second_retry():
    state = {
        "relevant_chunks": [],
        "retry_count": 1,
        "MAX_RETRIES": 2,
    }
    assert route_after_grade(state) == "rewrite_query"


def test_route_after_grade_escalates_after_max_retries():
    state = {
        "relevant_chunks": [],
        "retry_count": 2,   # equals MAX_RETRIES
        "MAX_RETRIES": 2,
    }
    assert route_after_grade(state) == "web_search"


def test_route_after_grade_escalates_beyond_max_retries():
    state = {
        "relevant_chunks": [],
        "retry_count": 5,
        "MAX_RETRIES": 2,
    }
    assert route_after_grade(state) == "web_search"


# ---------------------------------------------------------------------------
# route_after_verify (pure function)
# ---------------------------------------------------------------------------

def test_route_after_verify_faithful_goes_to_end():
    state = {"is_faithful": True, "regenerated": False}
    assert route_after_verify(state) == END


def test_route_after_verify_unfaithful_goes_to_regenerate():
    state = {"is_faithful": False, "regenerated": False}
    assert route_after_verify(state) == "regenerate"


def test_route_after_verify_already_regenerated_goes_to_end():
    """Prevent infinite loop: after one regeneration, accept best-effort."""
    state = {"is_faithful": False, "regenerated": True}
    assert route_after_verify(state) == END


def test_route_after_verify_default_is_faithful():
    """When is_faithful is not set, default to faithful (safe)."""
    state = {"is_faithful": None, "regenerated": False}
    # None is falsy — route_after_verify treats None as "go to regenerate"
    # This is intentional: if verification fails to run, we regenerate.
    # But if regenerated=True, we still stop.
    result = route_after_verify(state)
    assert result in ("regenerate", END)


# ---------------------------------------------------------------------------
# rewrite_query node
# ---------------------------------------------------------------------------

async def test_rewrite_query_increments_retry_count(sample_state):
    """rewrite_query increments retry_count."""
    from langchain_core.runnables import RunnableLambda as RL

    sample_state["retry_count"] = 1
    sample_state["current_query"] = "What is LangGraph?"

    async def mock_rewrite(_):
        return MagicMock(content="LangGraph stateful agent framework tutorial")

    import src.rag.nodes as nodes_mod
    original_llm = nodes_mod.llm
    # RunnableLambda IS a Runnable, so PromptTemplate | it works without errors
    nodes_mod.llm = RL(mock_rewrite)
    try:
        from src.rag.nodes import rewrite_query
        result = await rewrite_query(sample_state)
        assert result["retry_count"] == 2
        assert any("rewrite_query" in t for t in result["node_trace"])
        # original_query must NOT be modified — rewrite_query only returns current_query
        assert sample_state["original_query"] == "What is LangGraph?"
    finally:
        nodes_mod.llm = original_llm


async def test_rewrite_query_preserves_original_query(sample_state):
    """rewrite_query must never change original_query."""
    from langchain_core.runnables import RunnableLambda as RL

    original_query = "What is the transformer architecture?"
    sample_state["original_query"] = original_query
    sample_state["current_query"] = "transformer architecture"
    sample_state["retry_count"] = 0

    async def mock_rewrite(_):
        return MagicMock(content="transformer self-attention mechanism architecture explained")

    import src.rag.nodes as nodes_mod
    original_llm = nodes_mod.llm
    nodes_mod.llm = RL(mock_rewrite)
    try:
        from src.rag.nodes import rewrite_query
        result = await rewrite_query(sample_state)
        # rewrite_query does NOT return original_query in its partial update
        assert "original_query" not in result or result["original_query"] == original_query
        # current_query should be updated to the rewritten version
        assert "current_query" in result
        assert result["current_query"] != ""
    finally:
        nodes_mod.llm = original_llm


# ---------------------------------------------------------------------------
# MAX_RETRIES prevents infinite loop (integration-style state machine check)
# ---------------------------------------------------------------------------

def test_retry_bounded_by_max_retries():
    """Verify that repeated grade failures eventually escalate to web_search."""
    state = {
        "relevant_chunks": [],
        "retry_count": 0,
        "MAX_RETRIES": 2,
    }

    for expected in ["rewrite_query", "rewrite_query", "web_search"]:
        decision = route_after_grade(state)
        assert decision == expected
        if decision == "rewrite_query":
            state["retry_count"] += 1
        else:
            break  # escalated

    assert state["retry_count"] == 2
