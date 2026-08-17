"""
LangGraph workflow construction for Adaptive-RAG V2 — Stage B.

Responsibility of this module: ONLY graph structure.
  - Node registration
  - Edge wiring (plain and conditional)
  - Graph compilation

All node implementations live in src/rag/nodes.py.
All conditional routing functions live in src/tools/graph_tools.py.

Complete Stage B graph:

  START
    ↓
  [classify_query]
    ├── "general"  → [general_llm] → END
    ├── "search"   → [web_search] → [generate] → [verify_answer]
    │                                                 ├── faithful → END
    │                                                 └── unfaithful → [regenerate] → END
    └── "index"    → [retrieve_chunks] → [grade_context]
                                              ├── sufficient  → [generate] → [verify_answer] → ...
                                              ├── retry       → [rewrite_query] → [retrieve_chunks] (loop)
                                              └── escalate    → [web_search] → [generate] → ...
                                                  (after MAX_RETRIES)

Key invariants:
  - retry_count is bounded by MAX_RETRIES (enforced by route_after_grade)
  - regenerated flag is checked by route_after_verify to allow exactly one regeneration
  - original_query is never modified — current_query is updated by rewrite_query
  - node_trace records every node visited in order
"""

from langgraph.constants import END, START
from langgraph.graph.state import StateGraph

from src.models.state import State
from src.rag.nodes import (
    classify_query,
    generate,
    general_llm,
    grade_context,
    regenerate,
    retrieve_chunks,
    rewrite_query,
    verify_answer,
    web_search,
)
from src.tools.graph_tools import (
    route_after_classify,
    route_after_grade,
    route_after_verify,
)

# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------

graph = StateGraph(State)

# Register all nodes
graph.add_node("classify_query", classify_query)
graph.add_node("retrieve_chunks", retrieve_chunks)
graph.add_node("grade_context", grade_context)
graph.add_node("rewrite_query", rewrite_query)
graph.add_node("generate", generate)
graph.add_node("verify_answer", verify_answer)
graph.add_node("regenerate", regenerate)
graph.add_node("general_llm", general_llm)
graph.add_node("web_search", web_search)

# Entry point
graph.add_edge(START, "classify_query")

# classify_query → {retrieve_chunks, web_search, general_llm}
graph.add_conditional_edges("classify_query", route_after_classify)

# --- index path ---
# retrieve_chunks → grade_context (always)
graph.add_edge("retrieve_chunks", "grade_context")

# grade_context → {generate, rewrite_query, web_search}
graph.add_conditional_edges(
    "grade_context",
    route_after_grade,
    {
        "generate": "generate",
        "rewrite_query": "rewrite_query",
        "web_search": "web_search",  # escalation after MAX_RETRIES
    },
)

# rewrite_query → retrieve_chunks  (bounded loop via retry_count)
graph.add_edge("rewrite_query", "retrieve_chunks")

# --- search path (and escalation) ---
# web_search → generate (always)
graph.add_edge("web_search", "generate")

# --- generation and verification (shared by index and search paths) ---
# generate → verify_answer
graph.add_edge("generate", "verify_answer")

# verify_answer → {END, regenerate}
graph.add_conditional_edges(
    "verify_answer",
    route_after_verify,
    {
        END: END,
        "regenerate": "regenerate",
    },
)

# regenerate → END (one regeneration allowed; route_after_verify checks regenerated flag)
graph.add_edge("regenerate", END)

# --- general path ---
# general_llm → END (no verification; no document context to check against)
graph.add_edge("general_llm", END)

# Compile (sync — called once at import time)
builder = graph.compile()
