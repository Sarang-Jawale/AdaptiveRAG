"""
LangGraph State definition for Adaptive-RAG V2.

All node functions receive the full State dict and return a PARTIAL dict
containing only the keys they update.  LangGraph merges the partial update
into the accumulated state.

The `messages` field uses the add_messages reducer (append semantics).
All other fields use the default reducer (replace semantics — last write wins).

Stage A fields: messages, user_id, original_query, current_query, route,
                retrieved_chunks, relevant_chunks, context_str,
                retry_count, MAX_RETRIES, generated_answer, is_faithful,
                regenerated, node_trace, token_usage.

Stage B additions: web_sources — structured web evidence with title/url/snippet.
"""

from typing import Annotated, List, Optional

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class RetrievedChunk(TypedDict):
    """A single chunk returned from Qdrant, with full source metadata."""
    content: str
    doc_id: str
    chunk_id: str
    filename: str
    page: int
    chunk_index: int
    score: float


class WebSource(TypedDict):
    """A single result from Tavily web search."""
    title: str
    url: str
    content: str


class State(TypedDict):
    """Complete graph state for one query invocation."""

    # Conversation history — uses add_messages (append semantics)
    messages: Annotated[List[AnyMessage], add_messages]

    # Identity / isolation
    user_id: str

    # Query tracking
    original_query: str   # never mutated after classify_query sets it
    current_query: str    # may be rewritten by rewrite_query

    # Routing
    route: str            # "index" | "general" | "search"

    # Retrieval
    retrieved_chunks: List[RetrievedChunk]   # raw results from Qdrant
    relevant_chunks: List[RetrievedChunk]    # chunks that passed grading

    # Evidence
    context_str: str          # formatted document context for the generator
    web_sources: List[WebSource]  # structured web results (Stage B)

    # Loop control
    retry_count: int
    MAX_RETRIES: int

    # Generation
    generated_answer: str

    # Verification
    is_faithful: Optional[bool]
    regenerated: bool

    # Observability
    node_trace: List[str]
    token_usage: dict
