"""
Conditional edge routing functions for the LangGraph workflow.

These functions are pure (no I/O) and deterministic.  They inspect state
fields and return a node name string that LangGraph uses to dispatch to the
next node.

Stage A:
  route_after_classify — dispatch from classify_query to the three paths

Stage B:
  route_after_grade    — decide rewrite / generate / web escalation
  route_after_verify   — decide END vs regenerate
"""

from typing import Literal

from langgraph.constants import END

from src.models.state import State


# ---------------------------------------------------------------------------
# Stage A routing
# ---------------------------------------------------------------------------

def route_after_classify(
    state: State,
) -> Literal["retrieve_chunks", "web_search", "general_llm"]:
    """
    Map the classifier's route decision to the first downstream node.

    "index"   → retrieve_chunks
    "search"  → web_search
    "general" → general_llm  (default fallback for unrecognised values)
    """
    route = state.get("route", "general")
    if route == "index":
        return "retrieve_chunks"
    if route == "search":
        return "web_search"
    return "general_llm"


# ---------------------------------------------------------------------------
# Stage B routing
# ---------------------------------------------------------------------------

def route_after_grade(
    state: State,
) -> Literal["generate", "rewrite_query", "web_search"]:
    """
    After grade_context, decide the next action.

    Logic:
      - If relevant_chunks is non-empty (grader said "sufficient") → generate
      - If retry_count < MAX_RETRIES → rewrite_query (loop back to retrieve)
      - If retry_count >= MAX_RETRIES → web_search (escalate; fresh retrieval)
    """
    if state.get("relevant_chunks"):
        return "generate"

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("MAX_RETRIES", 2)

    if retry_count < max_retries:
        return "rewrite_query"

    # Retrieval has failed after MAX_RETRIES rewrites — escalate to web search.
    return "web_search"


def route_after_verify(
    state: State,
) -> Literal["__end__", "regenerate"]:
    """
    After verify_answer, decide whether to accept or regenerate.

    Logic:
      - If faithful → END
      - If already regenerated (one regeneration limit) → END (best-effort)
      - Otherwise → regenerate
    """
    if state.get("is_faithful", True):
        return END
    if state.get("regenerated", False):
        # Already regenerated once — avoid infinite loops; accept best-effort answer.
        return END
    return "regenerate"
